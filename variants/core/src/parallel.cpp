// The scheduler behind <vx/parallel.hpp>. Compiled for the baseline of the build: it runs on every CPU.
//
// A loop that goes parallel is a `Region` on its caller's stack: one `Share` per participant, a range of items that its
// owner takes from the front and thieves halve from the back, packed in one 64-bit word. The caller is participant 0
// and offers the region to idle workers by writing it into their mailboxes. It works until no share holds anything,
// takes back the offers nobody answered, and waits for the workers that did enter. So:
//
// - no worker is ever needed: the caller alone would finish the loop, only later;
// - a thread that waits for its loop runs nothing else, so nested loops cannot deadlock;
// - the workers are the arena's, but a region is only its caller's: any thread, a worker included, can open one.
//
// Where the ideas come from: the caller as a worker, and lines of its own for each worker instead of a shared counter,
// Highway's thread_pool; stealing half of a range, Rayon and oneTBB's auto partitioner; timing the first iterations to
// choose the granularity, ParlayLib; workers that wake each other, oneTBB. No code of theirs is used.

#include "vx/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <immintrin.h>
#include <linux/futex.h>
#include <mutex>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace vx {

    namespace {

        // ---- time ----------------------------------------------------------------------------------------------

        /// Ticks of the time stamp counter per nanosecond, measured once over 100 us (to about 1%: it only steers).
        double ticks_per_ns() {
            static const double ratio = [] {
                using Clock = std::chrono::steady_clock;
                const Clock::time_point t0 = Clock::now();
                const std::uint64_t c0 = __rdtsc();
                Clock::time_point t1 = t0;
                while (t1 - t0 < std::chrono::microseconds(100)) {
                    t1 = Clock::now();
                }
                const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
                return std::max(1e-3, static_cast<double>(__rdtsc() - c0) / ns);
            }();
            return ratio;
        }

        // The costs that decide, in ns (docs/parallel_design.md). They change the speed only.
        constexpr double k_trial = 150.0;        ///< the shortest first run worth trusting
        constexpr double k_worth_warm = 1500.0;  ///< the rest of a loop that repays a region with awake workers
        constexpr double k_worth_cold = 40000.0; ///< and with sleeping ones
        constexpr double k_share_warm = 1000.0;  ///< the work that repays one more awake worker
        constexpr double k_share_cold = 10000.0; ///< and one more sleeping worker
        constexpr double k_claim = 2000.0;       ///< the work a participant takes from its share the first time
        constexpr double k_claim_most = 20000.0; ///< claims double while they last less than half of this
        constexpr double k_claim_least = 200.0;  ///< the least it takes, near the end of its share
        constexpr double k_recruit = 2000.0;     ///< how often the caller of a region looks for idle workers
        constexpr double k_yield = 3000.0;       ///< how often a worker without work offers its core to another thread

        // ---- futex ---------------------------------------------------------------------------------------------

        using Word = std::atomic<std::uint32_t>;
        static_assert(sizeof(Word) == 4 && Word::is_always_lock_free);

        void futex_wait(Word& word, std::uint32_t expected) noexcept {
            syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
        }

        /// Wakes one waiter; true if there was one. Uses the address only: the word may be gone already, and a waiter
        /// that wakes for nothing checks its word again.
        bool futex_wake(Word* word) noexcept {
            return syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0) > 0;
        }

        // ---- the CPUs ------------------------------------------------------------------------------------------

        /// The numbers of a kernel CPU list such as `0-3,8`.
        std::vector<unsigned> parse_cpu_list(const std::string& text) {
            std::vector<unsigned> cpus;
            const char* p = text.c_str();
            while (*p >= '0' && *p <= '9') {
                char* end = nullptr;
                const unsigned long first = std::strtoul(p, &end, 10);
                unsigned long last = first;
                if (*end == '-') {
                    last = std::strtoul(end + 1, &end, 10);
                }
                for (unsigned long c = first; c <= last && c < CPU_SETSIZE; ++c) {
                    cpus.push_back(static_cast<unsigned>(c));
                }
                p = *end == ',' ? end + 1 : end;
            }
            return cpus;
        }

        std::string first_line(const std::string& path) {
            std::ifstream file(path);
            std::string line;
            std::getline(file, line);
            return line;
        }

        /// The CPUs in the calling thread's affinity mask, in the order workers should use them: one per physical core
        /// first, and on a hybrid Intel CPU the fast cores before the slow ones.
        std::vector<unsigned> available_cpus() {
            std::vector<unsigned> cpus;
            cpu_set_t mask;
            CPU_ZERO(&mask);
            if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
                for (unsigned c = 0; c < std::max(1U, std::thread::hardware_concurrency()); ++c) {
                    cpus.push_back(c);
                }
                return cpus;
            }
            const std::vector<unsigned> slow = parse_cpu_list(first_line("/sys/devices/cpu_atom/cpus"));
            std::vector<unsigned> by_rank[3];
            for (unsigned c = 0; c < CPU_SETSIZE; ++c) {
                if (!CPU_ISSET(c, &mask)) {
                    continue;
                }
                const std::vector<unsigned> siblings = parse_cpu_list(
                    first_line("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"));
                const bool second_of_core = !siblings.empty() && siblings.front() != c;
                const bool is_slow = std::find(slow.begin(), slow.end(), c) != slow.end();
                by_rank[second_of_core ? 2 : (is_slow ? 1 : 0)].push_back(c);
            }
            for (const std::vector<unsigned>& rank : by_rank) {
                cpus.insert(cpus.end(), rank.begin(), rank.end());
            }
            return cpus;
        }

        /// Whole CPUs granted by the cgroup's quota, rounded up; 0 when there is none (or none that can be read).
        unsigned cgroup_quota() {
            double quota = 0.0, period = 0.0;
            std::ifstream v2("/sys/fs/cgroup/cpu.max"); // "<quota> <period>", or "max <period>"
            if (!(v2 >> quota >> period)) {
                std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
                if (!(q >> quota && p >> period)) {
                    return 0;
                }
            }
            return quota > 0.0 && period > 0.0 ? static_cast<unsigned>(std::min(1e6, std::ceil(quota / period))) : 0;
        }

        /// `VX_NUM_THREADS`, or 0 when it is not a positive number.
        unsigned threads_from_environment() {
            const char* text = std::getenv("VX_NUM_THREADS");
            if (text == nullptr) {
                return 0;
            }
            char* end = nullptr;
            const long value = std::strtol(text, &end, 10);
            return *end == '\0' && value > 0 ? static_cast<unsigned>(std::min(value, 1L << 20)) : 0;
        }

        // ---- a region ------------------------------------------------------------------------------------------

        constexpr unsigned k_most_threads = 256;

        /// Positions `[front, back)` in one word, so that the owner and the thieves settle who takes what with one
        /// compare-and-swap. A share shows a range twice only if it holds those very positions again, so a delayed
        /// compare-and-swap that succeeds is still right.
        constexpr std::uint64_t pack(std::uint32_t front, std::uint32_t back) noexcept {
            return static_cast<std::uint64_t>(front) << 32 | back;
        }
        constexpr std::uint32_t front_of(std::uint64_t range) noexcept {
            return static_cast<std::uint32_t>(range >> 32);
        }
        constexpr std::uint32_t back_of(std::uint64_t range) noexcept { return static_cast<std::uint32_t>(range); }

        /// What the worker of a share does: in the region, out of it, or in it with a caller that sleeps until it is
        /// out.
        enum State : std::uint32_t { k_inside, k_left, k_awaited };

        struct alignas(128) Share {
            std::atomic<std::uint64_t> range;
            Word state;
            unsigned worker; ///< who was offered this share last: the caller's note
        };

        struct alignas(512) Region {
            void (*call)(void*, unsigned, std::size_t, std::size_t);
            void* context;
            std::size_t items, unit;          ///< a position stands for `unit` items
            std::uint32_t claim, claim_least; ///< in positions
            std::uint64_t claim_ticks;        ///< what a claim may grow to
            unsigned most;                    ///< the shares there may be
            std::atomic<unsigned> shares;     ///< the shares there are: the caller adds some when workers become idle
            unsigned mxcsr;
            std::atomic<bool> cancelled{false};
            std::atomic<bool> failed{false};
            std::exception_ptr error; ///< written by the one that set `failed`, read once everyone has left
            std::atomic<unsigned> sleepers{0}, next_sleeper{0};
            Word* bed[k_most_threads]; ///< of the workers that slept when they were offered a share
            /// The shares, made by `open` as needed: setting all of them would cost more than a small region.
            alignas(Share) std::byte storage[k_most_threads * sizeof(Share)];

            [[nodiscard]] Share& share(unsigned k) noexcept {
                return *std::launder(reinterpret_cast<Share*>(storage + k * sizeof(Share)));
            }
        };
        static_assert(alignof(Region) > k_most_threads, "the low bits of a Region's address hold a share's number");

        using Offer = std::uintptr_t; ///< a region's address with a share's number in its low bits
        constexpr Offer k_idle = 0;   ///< the mailbox of a worker that may be offered work
        constexpr Offer k_busy = 1;   ///< and of one inside a region

        /// Runs positions `[front, back)`; an exception cancels the region.
        void execute(Region& r, unsigned me, std::uint32_t front, std::uint32_t back) noexcept {
            try {
                r.call(r.context, me, front * r.unit, std::min(r.items, back * r.unit));
            } catch (...) {
                if (!r.failed.exchange(true, std::memory_order_acq_rel)) {
                    r.error = std::current_exception();
                }
                r.cancelled.store(true, std::memory_order_relaxed);
            }
        }

        /// Moves the back half of another share into `me`'s, which is empty. False if every share was seen empty.
        bool steal(Region& r, unsigned me) noexcept {
            const unsigned shares = r.shares.load(std::memory_order_acquire);
            for (unsigned d = 1; d < shares; ++d) {
                Share& victim = r.share(me + d < shares ? me + d : me + d - shares);
                std::uint64_t range = victim.range.load(std::memory_order_relaxed);
                while (front_of(range) < back_of(range)) {
                    const std::uint32_t middle = front_of(range) + (back_of(range) - front_of(range)) / 2;
                    if (victim.range.compare_exchange_weak(range, pack(front_of(range), middle),
                                                           std::memory_order_relaxed)) {
                        r.share(me).range.store(pack(middle, back_of(range)), std::memory_order_relaxed);
                        return true;
                    }
                }
            }
            return false;
        }

        /// What a participant ran: the measure of the body's cost.
        struct Work {
            std::uint64_t ticks = 0;
            std::uint64_t positions = 0;
        };

        /// Works until every share looks empty (a range between two shares may be missed: its thief will run it).
        /// `between(left)` is called after each claim, with what is left in this participant's share.
        template<class Between>
        void work(Region& r, unsigned me, Work& done, Between&& between) noexcept {
            Share& own = r.share(me);
            std::uint32_t claim = r.claim;
            do {
                std::uint64_t range = own.range.load(std::memory_order_relaxed);
                while (front_of(range) < back_of(range)) {
                    if (r.cancelled.load(std::memory_order_relaxed)) {
                        own.range.store(0, std::memory_order_relaxed);
                        break;
                    }
                    // At most a quarter of what is left, so that the last claims are short and everyone ends together.
                    const std::uint32_t front = front_of(range);
                    const std::uint32_t left = back_of(range) - front;
                    const std::uint32_t take =
                        std::min(left, std::max(std::min(r.claim_least, claim), std::min(claim, left / 4)));
                    if (!own.range.compare_exchange_weak(range, pack(front + take, back_of(range)),
                                                         std::memory_order_relaxed)) {
                        continue;
                    }
                    const std::uint64_t t0 = __rdtsc();
                    execute(r, me, front, front + take);
                    const std::uint64_t ticks = __rdtsc() - t0;
                    done.ticks += ticks;
                    done.positions += take;
                    // Short claims first, for the caller recruits between them; then longer ones, for each costs a
                    // locked instruction that waits for the stores before it. Items need not cost the same either:
                    // follow the cost where this participant works.
                    if (ticks > 2 * r.claim_ticks) {
                        claim = std::max(1U, claim / 2);
                    } else if (take == claim && ticks < r.claim_ticks / 2 && claim < (1U << 30)) {
                        claim *= 2;
                    }
                    between(t0 + ticks, left - take);
                    range = own.range.load(std::memory_order_relaxed);
                }
            } while (steal(r, me));
        }

        /// Wakes sleeping workers of the region until two really woke: each of them will wake two more.
        void wake_two(Region& r) noexcept {
            const unsigned count = r.sleepers.load(std::memory_order_acquire);
            unsigned woken = 0;
            while (woken < 2 && r.next_sleeper.load(std::memory_order_relaxed) < count) {
                const unsigned i = r.next_sleeper.fetch_add(1, std::memory_order_relaxed);
                if (i < count && r.bed[i]->exchange(0, std::memory_order_seq_cst) != 0 && futex_wake(r.bed[i])) {
                    ++woken;
                }
            }
        }

        struct alignas(128) Worker {
            std::atomic<Offer> mail{k_idle};
            alignas(128) Word asleep{0};
        };

        constinit thread_local Arena* t_current = nullptr;
        constinit thread_local unsigned t_worker = 0; ///< this thread's number among its arena's workers, or 0

    } // namespace

    // ---- the arena -------------------------------------------------------------------------------------------------

    struct Arena::Impl {
        unsigned threads = 1;
        bool pin = false;
        double per_ns = 1.0;
        std::uint64_t spin_ticks = 0;
        std::uint64_t yield_ticks = 0;
        std::vector<unsigned> cpus;
        std::unique_ptr<Worker[]> workers; ///< 1 .. threads - 1; the caller has none
        std::vector<std::thread> running;
        std::once_flag started;
        std::atomic<unsigned> alive{0}; ///< the workers that could be started
        std::atomic<bool> stopping{false};
        alignas(128) std::atomic<std::uint64_t> last_used{0}; ///< when a region last closed
        std::atomic<std::uint64_t> last_missed{0};            ///< when a loop last stayed alone because workers slept
        std::atomic<float> missed{0.0F};                      ///< the work of such loops, in ns, while they come close

        void start(Arena& arena);
        void live(Arena& arena, unsigned me) noexcept;
        [[nodiscard]] Offer next_offer(Worker& w) noexcept;
        [[nodiscard]] bool offer(Region& r, unsigned k, unsigned worker) noexcept;
        void recruit(Region& r, bool wake) noexcept;
        void leave_no_one(Region& r, Work& done) noexcept;
        [[nodiscard]] bool worth_waking(double left_ns, std::uint64_t now) noexcept;
        [[nodiscard]] Work open(const Loop& loop, std::size_t unit, std::uint32_t first, std::uint32_t positions,
                                unsigned want, double ns_per_position);
    };

    void Arena::Impl::start(Arena& arena) {
        // The workers block every signal: those of the process go to threads that expect them.
        sigset_t all, before;
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        try {
            running.reserve(threads - 1);
            for (unsigned i = 1; i < threads; ++i) {
                running.emplace_back([this, &arena, i] { live(arena, i); });
            }
        } catch (const std::exception&) {
            // The system gives no more threads: the arena works with those it has.
        }
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        alive.store(static_cast<unsigned>(running.size()), std::memory_order_release);
    }

    /// Waits for an offer: looks for `spin_ticks`, then sleeps. `k_idle` when the arena closes.
    Offer Arena::Impl::next_offer(Worker& w) noexcept {
        for (;;) {
            const std::uint64_t t0 = __rdtsc();
            std::uint64_t yield_at = yield_ticks;
            std::uint64_t waited = 0;
            do {
                for (int i = 0; i < 16; ++i) {
                    Offer offer = w.mail.load(std::memory_order_relaxed);
                    if (offer != k_idle && w.mail.compare_exchange_strong(offer, k_busy, std::memory_order_acquire)) {
                        return offer;
                    }
                    _mm_pause();
                }
                if (stopping.load(std::memory_order_relaxed)) {
                    return k_idle;
                }
                // The kernel may have put this thread on the core of one that works, the caller even: let it run. When
                // nothing else wants the core this costs a system call, some 0.2 us.
                waited = __rdtsc() - t0;
                if (waited >= yield_at) {
                    sched_yield();
                    yield_at = waited + yield_ticks;
                }
            } while (waited < spin_ticks);
            // Either the caller sees `asleep` after it wrote its offer, or this load sees the offer: all are seq_cst.
            w.asleep.store(1, std::memory_order_seq_cst);
            if (w.mail.load(std::memory_order_seq_cst) == k_idle && !stopping.load(std::memory_order_seq_cst)) {
                while (w.asleep.load(std::memory_order_acquire) != 0) {
                    futex_wait(w.asleep, 1);
                }
            }
            w.asleep.store(0, std::memory_order_relaxed);
        }
    }

    void Arena::Impl::live(Arena& arena, unsigned me) noexcept {
        t_current = &arena;
        t_worker = me;
        if (pin) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpus[me % cpus.size()], &mask);
            pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
        }
        Worker& w = workers[me];
        for (;;) {
            const Offer offer = next_offer(w);
            if (offer == k_idle) {
                return;
            }
            const auto k = static_cast<unsigned>(offer % alignof(Region));
            Region& r = *reinterpret_cast<Region*>(offer - k);
            wake_two(r);
            if ((_mm_getcsr() & ~0x3FU) != r.mxcsr) { // all of it but the exception flags
                _mm_setcsr(r.mxcsr);
            }
            Work done;
            work(r, k, done, [](std::uint64_t, std::uint32_t) {});
            // Open to the next offer before leaving: the caller may open its next region at once. After the exchange
            // this region may be gone, and only the address of its word is used.
            Word* const state = &r.share(k).state;
            w.mail.store(k_idle, std::memory_order_release);
            if (state->exchange(k_left, std::memory_order_acq_rel) == k_awaited) {
                futex_wake(state);
            }
        }
    }

    /// Offers share k to a worker that looked idle; false if another loop has it by now.
    bool Arena::Impl::offer(Region& r, unsigned k, unsigned worker) noexcept {
        r.share(k).worker = worker;
        Offer idle = k_idle;
        if (workers[worker].mail.compare_exchange_strong(idle, reinterpret_cast<Offer>(&r) + k,
                                                         std::memory_order_seq_cst)) {
            return true;
        }
        r.share(k).state.store(k_left, std::memory_order_relaxed);
        return false;
    }

    /// Offers the shares that have no worker (none yet, or one that left) to the workers that have become idle: those
    /// of a loop that has ended, or that found nothing to steal here a moment ago. They start by stealing.
    void Arena::Impl::recruit(Region& r, bool wake) noexcept {
        const unsigned count = alive.load(std::memory_order_relaxed);
        unsigned d = 0;
        for (unsigned k = 1; k < r.most; ++k) {
            const bool fresh = k == r.shares.load(std::memory_order_relaxed);
            if (!fresh && r.share(k).state.load(std::memory_order_acquire) != k_left) {
                continue;
            }
            for (;; ++d) {
                if (d == count) {
                    return;
                }
                const unsigned i = 1 + (t_worker + d) % count;
                if (workers[i].mail.load(std::memory_order_relaxed) == k_idle &&
                    (wake || workers[i].asleep.load(std::memory_order_relaxed) == 0)) {
                    break;
                }
            }
            const unsigned i = 1 + (t_worker + d++) % count;
            if (fresh) {
                new (&r.share(k)) Share{};
                r.shares.store(k + 1, std::memory_order_release);
            } else {
                r.share(k).state.store(k_inside, std::memory_order_relaxed);
            }
            if (offer(r, k, i) && workers[i].asleep.exchange(0, std::memory_order_seq_cst) != 0) {
                futex_wake(&workers[i].asleep);
            }
        }
    }

    /// The end of a region on its caller, once no share holds anything: withdraws the offers nobody answered and waits
    /// for the workers inside, helping when one of them has work to share again.
    void Arena::Impl::leave_no_one(Region& r, Work& done) noexcept {
        const unsigned shares = r.shares.load(std::memory_order_relaxed);
        for (unsigned k = 1; k < shares; ++k) {
            Word& state = r.share(k).state;
            if (state.load(std::memory_order_acquire) == k_left) {
                continue;
            }
            Offer offer = reinterpret_cast<Offer>(&r) + k;
            std::atomic<Offer>& mail = workers[r.share(k).worker].mail;
            if (mail.load(std::memory_order_relaxed) == offer &&
                mail.compare_exchange_strong(offer, k_idle, std::memory_order_relaxed)) {
                continue;
            }
            const std::uint64_t t0 = __rdtsc();
            while (state.load(std::memory_order_acquire) != k_left) {
                for (int i = 0; i < 32 && state.load(std::memory_order_acquire) != k_left; ++i) {
                    _mm_pause();
                }
                if (steal(r, 0)) {
                    work(r, 0, done, [](std::uint64_t, std::uint32_t) {});
                } else if (__rdtsc() - t0 > spin_ticks) {
                    std::uint32_t inside = k_inside;
                    if (state.compare_exchange_strong(inside, k_awaited, std::memory_order_acq_rel)) {
                        while (state.load(std::memory_order_acquire) == k_awaited) {
                            futex_wait(state, k_awaited);
                        }
                    }
                }
            }
        }
    }

    /// Runs positions `[first, positions)` of the loop on up to `want` threads. Gives what the caller ran.
    Work Arena::Impl::open(const Loop& loop, std::size_t unit, std::uint32_t first, std::uint32_t positions,
                           unsigned want, double ns_per_position) {
        Region r;
        r.call = loop.call;
        r.context = loop.context;
        r.items = loop.items;
        r.unit = unit;
        const auto claim_of = [&](double ns) {
            return static_cast<std::uint32_t>(std::clamp(ns / std::max(ns_per_position, 1e-6), 1.0, 1e9));
        };
        r.claim = claim_of(k_claim);
        r.claim_least = claim_of(k_claim_least);
        r.claim_ticks = static_cast<std::uint64_t>(k_claim_most * per_ns);
        r.mxcsr = _mm_getcsr() & ~0x3FU;

        // One share for the caller and one per worker that looks idle, starting after this thread's own number.
        const unsigned count = alive.load(std::memory_order_acquire);
        const std::uint32_t total = positions - first;
        want = static_cast<unsigned>(std::min<std::uint32_t>(std::min({want, k_most_threads, count + 1}), total));
        new (&r.share(0)) Share{};
        unsigned shares = 1;
        for (unsigned d = 0; d < count && shares < want; ++d) {
            const unsigned i = 1 + (t_worker + d) % count;
            if (workers[i].mail.load(std::memory_order_relaxed) == k_idle) {
                (new (&r.share(shares)) Share{})->worker = i;
                ++shares;
            }
        }
        r.most = want;
        r.shares.store(shares, std::memory_order_relaxed);
        const auto cut = [&](unsigned k) {
            return first + static_cast<std::uint32_t>(static_cast<std::uint64_t>(total) * k / shares);
        };
        for (unsigned k = 0; k < shares; ++k) {
            r.share(k).range.store(pack(cut(k), cut(k + 1)), std::memory_order_relaxed);
        }
        unsigned sleepers = 0;
        for (unsigned k = 1; k < shares; ++k) {
            Word& asleep = workers[r.share(k).worker].asleep;
            if (offer(r, k, r.share(k).worker) && asleep.load(std::memory_order_seq_cst) != 0) {
                r.bed[sleepers++] = &asleep;
            }
        }
        if (sleepers != 0) {
            r.sleepers.store(sleepers, std::memory_order_release);
            wake_two(r);
        }

        Work done;
        std::uint64_t next_look = __rdtsc() + static_cast<std::uint64_t>(k_recruit * per_ns);
        work(r, 0, done, [&](std::uint64_t now, std::uint32_t left) {
            if (now >= next_look) {
                const double left_ns = static_cast<double>(left) * ns_per_position;
                if (left_ns >= k_share_warm) {
                    recruit(r, left_ns >= k_worth_cold);
                }
                next_look = now + static_cast<std::uint64_t>(k_recruit * per_ns);
            }
        });
        leave_no_one(r, done);
        last_used.store(__rdtsc(), std::memory_order_relaxed);
        if (r.failed.load(std::memory_order_acquire)) {
            std::rethrow_exception(r.error);
        }
        return done;
    }

    /// Whether to wake workers for a loop that alone does not repay it, with `left_ns` to do: yes once such loops,
    /// close to one another, have added up to what does. The workers then stay awake for the next ones.
    bool Arena::Impl::worth_waking(double left_ns, std::uint64_t now) noexcept {
        const auto since = static_cast<std::int64_t>(now - last_missed.load(std::memory_order_relaxed));
        const double before =
            since < static_cast<std::int64_t>(spin_ticks) ? missed.load(std::memory_order_relaxed) : 0;
        const double total = before + left_ns;
        const bool enough = total >= k_worth_cold;
        last_missed.store(now, std::memory_order_relaxed);
        missed.store(enough ? 0.0F : static_cast<float>(total), std::memory_order_relaxed);
        return enough;
    }

    Arena::Arena(const ArenaOptions& options) : impl_(std::make_unique<Impl>()) {
        if (options.spin.count() < 0) {
            errors::throw_invalid("vx::Arena", "the spin time cannot be negative");
        }
        Impl& a = *impl_;
        a.cpus = available_cpus();
        const unsigned quota = cgroup_quota();
        const auto usable = static_cast<unsigned>(a.cpus.size());
        const unsigned limit = quota != 0 ? std::min(quota, usable) : usable;
        a.threads = std::min(k_most_threads, options.threads != 0 ? options.threads : limit);
        a.pin = options.pin;
        a.per_ns = ticks_per_ns();
        // With more threads than CPUs, a worker that looks for work holds back one that has some.
        const double spin_ns = 1000.0 * static_cast<double>(options.spin.count());
        a.spin_ticks = static_cast<std::uint64_t>((a.threads > limit ? std::min(spin_ns, 2000.0) : spin_ns) * a.per_ns);
        a.yield_ticks = static_cast<std::uint64_t>(k_yield * a.per_ns);
        a.workers = std::make_unique<Worker[]>(a.threads);
    }

    Arena::~Arena() {
        Impl& a = *impl_;
        a.stopping.store(true, std::memory_order_seq_cst);
        for (std::size_t i = 1; i <= a.running.size(); ++i) {
            if (a.workers[i].asleep.exchange(0, std::memory_order_seq_cst) != 0) {
                futex_wake(&a.workers[i].asleep);
            }
        }
        for (std::thread& t : a.running) {
            t.join();
        }
    }

    unsigned Arena::threads() const noexcept { return impl_->threads; }

    Arena& Arena::current() {
        if (t_current != nullptr) {
            return *t_current;
        }
        // Never destroyed: a program may exit while a worker sleeps, or from inside a loop.
        static Arena* const shared = new Arena({.threads = threads_from_environment()});
        return *shared;
    }

    Arena::Scope::Scope(Arena& arena) noexcept : previous_(std::exchange(t_current, &arena)) {}
    Arena::Scope::~Scope() { t_current = previous_; }

    void Arena::run(const Loop& loop, const LoopOptions& options) {
        const std::size_t n = loop.items;
        if (n == 0) {
            return;
        }
        Impl& a = *impl_;
        const Scope scope(*this);
        const unsigned limit = options.max_threads != 0 ? std::min(options.max_threads, a.threads) : a.threads;
        if (limit == 1 || n == 1) {
            loop.call(loop.context, 0, 0, n);
            return;
        }

        const auto size = static_cast<double>(loop.item_size);
        const auto items = static_cast<double>(n);
        const double before = static_cast<double>(loop.cost->load(std::memory_order_relaxed)) * size;
        const auto learn = [&](double ns_per_item) { // half of the new measure: one odd run does not decide the next
            const double now = before > 0.0 ? 0.5 * (before + ns_per_item) : ns_per_item;
            loop.cost->store(static_cast<float>(now / size), std::memory_order_relaxed);
        };
        double cost = options.ns_per_item > 0.0 ? options.ns_per_item * size : before; // ns per item; 0: unknown

        const std::uint64_t start = __rdtsc();
        // The workers look for work during `spin_ticks` after a region. The difference is signed: another thread may
        // have closed one just now.
        const auto idle_ticks = static_cast<std::int64_t>(start - a.last_used.load(std::memory_order_relaxed));
        const bool warm = idle_ticks < static_cast<std::int64_t>(a.spin_ticks);
        // Decided once per loop, when what is left would repay a region with awake workers.
        bool asked = false, answer = false;
        const auto worth_it = [&](double left_ns, std::uint64_t now) {
            if (left_ns < k_worth_warm) {
                return false;
            }
            if (warm || left_ns >= k_worth_cold) {
                return true;
            }
            if (!asked) {
                asked = true;
                answer = a.worth_waking(left_ns, now);
            }
            return answer;
        };

        std::size_t done = 0;
        if (!worth_it(cost * items, start)) {
            // Unknown, or thought too short: start alone, and look at the clock now and then.
            const std::size_t least =
                cost > 0.0 ? static_cast<std::size_t>(std::clamp(k_trial / cost, 1.0, 1e18)) : std::size_t{1};
            for (std::size_t step = least;;) {
                const std::size_t end = n - done > step ? done + step : n;
                loop.call(loop.context, 0, done, end);
                done = end;
                const std::uint64_t now = __rdtsc();
                const double ns = static_cast<double>(now - start) / a.per_ns;
                cost = ns / static_cast<double>(done);
                if (ns < k_trial) {
                    if (done == n) {
                        return;
                    }
                    step *= 2;
                    continue;
                }
                const bool open = done < n && worth_it(cost * static_cast<double>(n - done), now);
                if (open || done == n) {
                    learn(cost);
                }
                if (done == n) {
                    return;
                }
                if (open) {
                    break;
                }
                step = std::max(step, (n - done + 1) / 2);
            }
        }

        std::call_once(a.started, [&] { a.start(*this); });
        const std::size_t unit = 1 + (n - 1) / 0x80000000U; // the shares count positions in 32 bits
        const std::size_t first = done / unit + (done % unit != 0 ? 1 : 0);
        const std::size_t positions = (n - 1) / unit + 1;
        if (first * unit > done) { // up to the next whole position
            loop.call(loop.context, 0, done, std::min(n, first * unit));
        }
        if (first >= positions) {
            return;
        }
        const double shares =
            1.0 + std::ceil(cost * static_cast<double>(n - done) / (warm || answer ? k_share_warm : k_share_cold));
        const Work mine = a.open(loop, unit, static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(positions),
                                 static_cast<unsigned>(std::min(static_cast<double>(limit), shares)),
                                 cost * static_cast<double>(unit));
        if (mine.positions != 0) {
            learn(static_cast<double>(mine.ticks) / a.per_ns / static_cast<double>(mine.positions * unit));
        }
    }

} // namespace vx
