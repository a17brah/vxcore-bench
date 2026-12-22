#pragma once

/// Parallel loops and reductions on a group of threads (`Arena`), cheap enough for loops of a few microseconds and
/// balanced for large or uneven ones. Design, sources and measurements: docs/parallel_design.md.
///
///     vx::parallel_for(n, [&](std::size_t i) { out[i] = price(i); });
///     vx::parallel_for(n, [&](std::size_t begin, std::size_t end) { vx::array::exp(...); });      // a range at a time
///     vx::parallel_blocks(paths, 4096, [&](const vx::Block& b) { simulate(b, scratch[b.worker]); });
///     double s = vx::parallel_reduce(n, 4096, 0.0, [&](const vx::Block& b) { return sum(b); }, std::plus<>{});
///
///     vx::Arena arena({.threads = 8});       // a group of threads of its own
///     arena.parallel_for(n, body);
///     vx::Arena::Scope use(arena);           // the free functions of this thread use `arena` from here on
///
/// The free functions use the current arena: the one the calling code already runs in, else the thread's `Scope`, else
/// one shared by the process, made on first use with a thread per CPU available (`VX_NUM_THREADS` lowers it).
///
/// **When a loop runs in parallel.** The calling thread always works. It starts the loop alone and calls in workers
/// once the time the first iterations took says that the rest is worth it; the body's cost is remembered, so that later
/// calls decide at once (it is remembered per type of body: every lambda has its own). A loop too short to gain runs on
/// the caller, for some tens of nanoseconds of overhead. No memory is allocated, and a worker that has not woken when
/// the work runs out is not waited for.
///
/// **What the result depends on.** Every index (or block) is processed exactly once. Which thread takes it, and how
/// `parallel_for` cuts its ranges, depends on timing, so a body writes what belongs to its own indices, and uses
/// `Block::worker` for scratch memory only. The blocks of `parallel_blocks` and `parallel_reduce` depend on `n` and
/// `block` alone, and the partial results are folded in block order on the caller: a reduction has the same bits with
/// any number of threads, one included. Changing `block` may change its last bits.
///
/// **Nesting and sharing.** A loop may run inside another, and several threads may use one arena at once: each takes
/// the workers that are idle at that moment, and always finishes on its own if there are none. A thread that waits for
/// its loop only runs that loop's work, never another's. The iterations of a loop must not wait for one another.
///
/// **Exceptions.** If a body throws, the work not yet started is dropped, and one of the exceptions is rethrown on the
/// caller once the workers have left the loop.
///
/// Workers run with the caller's floating-point control state (rounding, flush-to-zero). A process that calls `fork()`
/// must not use an arena made before it in the child.

#include "vx/base/error.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace vx {

    /// A block of a loop: items `[begin, end)`, the `index`-th block. `worker` tells apart the threads that run the
    /// loop at the same time: it is below `Arena::threads()`, and only one thread has it at a time within a loop.
    struct Block {
        std::size_t index;
        std::size_t begin;
        std::size_t end;
        unsigned worker;
    };

    /// Hints for one loop: they change its speed, never its result.
    struct LoopOptions {
        unsigned max_threads = 0; ///< use at most this many threads, the caller included; 0: all of the arena's
        double ns_per_item = 0.0; ///< the cost of one item (an index), when known; 0: measured
    };

    struct ArenaOptions {
        unsigned threads = 0; ///< the threads that may work at once, the caller included; 0: one per available CPU
        /// Workers stay on one CPU each, taken from the available ones: one per physical core first, the fast cores of
        /// a hybrid CPU before the others. The calling thread is never pinned.
        bool pin = false;
        /// How long an idle worker looks for the next loop before it sleeps. Longer keeps a run of loops with gaps
        /// fast; shorter frees the CPU sooner.
        std::chrono::microseconds spin{100};
    };

    /// A group of threads that run loops: the calling thread and `threads() - 1` workers, started by the first loop
    /// that needs them.
    class Arena {
      public:
        explicit Arena(const ArenaOptions& options = {});
        /// Joins the workers. No loop may be running.
        ~Arena();
        Arena(const Arena&) = delete;
        Arena& operator=(const Arena&) = delete;

        /// The most threads a loop uses, the caller included.
        [[nodiscard]] unsigned threads() const noexcept;

        /// `body(i)` for every i in `[0, n)`, or `body(begin, end)` on ranges that cover it.
        template<class F>
            requires(std::invocable<F&, std::size_t> || std::invocable<F&, std::size_t, std::size_t>)
        void parallel_for(std::size_t n, F&& body, const LoopOptions& options = {}) {
            using Body = std::remove_reference_t<F>;
            if constexpr (std::is_function_v<Body>) { // no address to an object: loop over a pointer to it
                parallel_for(n, std::decay_t<F>(body), options);
                return;
            } else {
                static constinit std::atomic<float> cost{0.0F}; // of an item of this body, as last measured
                const auto call = [](void* context, unsigned, std::size_t begin, std::size_t end) {
                    Body& f = *static_cast<Body*>(context);
                    if constexpr (std::invocable<Body&, std::size_t>) {
                        for (std::size_t i = begin; i < end; ++i) {
                            f(i);
                        }
                    } else {
                        f(begin, end);
                    }
                };
                run({n, 1, call, address(body), &cost}, options);
            }
        }

        /// `body(b)` for every block of `block` items of `[0, n)`; the last one may be short. Throws `argument.invalid`
        /// for `block` 0.
        template<std::invocable<const Block&> F>
        void parallel_blocks(std::size_t n, std::size_t block, F&& body, const LoopOptions& options = {}) {
            using Body = std::remove_reference_t<F>;
            struct Context {
                Body* body;
                std::size_t n, block;
            };
            static constinit std::atomic<float> cost{0.0F};
            if (block == 0) {
                errors::throw_invalid("vx::parallel_blocks", "a block needs at least one item");
            }
            const auto call = [](void* context, unsigned worker, std::size_t begin, std::size_t end) {
                const Context& c = *static_cast<const Context*>(context);
                for (std::size_t b = begin; b < end; ++b) {
                    const std::size_t first = b * c.block;
                    (*c.body)(Block{b, first, first + std::min(c.block, c.n - first), worker});
                }
            };
            Context context{std::addressof(body), n, block};
            run({n / block + (n % block != 0 ? 1 : 0), block, call, &context, &cost}, options);
        }

        /// `fold(... fold(fold(init, P0), P1) ..., Pm)`, with `Pb = map(b)` over the blocks of `parallel_blocks`: the
        /// same bits whatever the number of threads. `fold` runs on the caller only.
        template<std::movable T, std::invocable<const Block&> Map, class Fold = std::plus<>>
            requires std::default_initializable<T> &&
                     std::convertible_to<std::invoke_result_t<Map&, const Block&>, T> &&
                     std::convertible_to<std::invoke_result_t<Fold&, T, T>, T>
        [[nodiscard]] T parallel_reduce(std::size_t n, std::size_t block, T init, Map&& map, Fold&& fold = {},
                                        const LoopOptions& options = {}) {
            if (block == 0) {
                errors::throw_invalid("vx::parallel_reduce", "a block needs at least one item");
            }
            const std::size_t blocks = n / block + (n % block != 0 ? 1 : 0);
            // A std::vector<bool> packs its elements, which threads cannot write apart: hold each in a struct.
            struct Partial {
                T value{};
            };
            const auto reduce = [&](Partial* partials) {
                parallel_blocks(
                    n, block, [&map, partials](const Block& b) { partials[b.index].value = map(b); }, options);
                for (std::size_t b = 0; b < blocks; ++b) {
                    init = fold(std::move(init), std::move(partials[b].value));
                }
            };
            constexpr std::size_t k_on_stack = std::clamp<std::size_t>(4096 / sizeof(Partial), 1, 64);
            if (blocks <= k_on_stack) {
                std::array<Partial, k_on_stack> partials;
                reduce(partials.data());
            } else {
                std::vector<Partial> partials(blocks);
                reduce(partials.data());
            }
            return init;
        }

        /// The arena the free functions use on this thread.
        [[nodiscard]] static Arena& current();

        /// Makes `arena` the current one of this thread until the end of the scope.
        class Scope {
          public:
            explicit Scope(Arena& arena) noexcept;
            ~Scope();
            Scope(const Scope&) = delete;
            Scope& operator=(const Scope&) = delete;

          private:
            Arena* previous_;
        };

      private:
        struct Impl;

        /// A loop without its types: `call(context, worker, begin, end)` runs items `[begin, end)`.
        struct Loop {
            std::size_t items;
            std::size_t item_size; ///< the user's indices per item, the unit of `cost` and `LoopOptions::ns_per_item`
            void (*call)(void* context, unsigned worker, std::size_t begin, std::size_t end);
            void* context;
            std::atomic<float>* cost;
        };

        template<class F>
        [[nodiscard]] static void* address(F& f) noexcept {
            return const_cast<void*>(static_cast<const void*>(std::addressof(f)));
        }

        void run(const Loop& loop, const LoopOptions& options);

        std::unique_ptr<Impl> impl_;
    };

    /// `Arena::parallel_for` on the current arena.
    template<class F>
        requires(std::invocable<F&, std::size_t> || std::invocable<F&, std::size_t, std::size_t>)
    void parallel_for(std::size_t n, F&& body, const LoopOptions& options = {}) {
        Arena::current().parallel_for(n, std::forward<F>(body), options);
    }

    /// `Arena::parallel_blocks` on the current arena.
    template<std::invocable<const Block&> F>
    void parallel_blocks(std::size_t n, std::size_t block, F&& body, const LoopOptions& options = {}) {
        Arena::current().parallel_blocks(n, block, std::forward<F>(body), options);
    }

    /// `Arena::parallel_reduce` on the current arena.
    template<std::movable T, std::invocable<const Block&> Map, class Fold = std::plus<>>
    [[nodiscard]] T parallel_reduce(std::size_t n, std::size_t block, T init, Map&& map, Fold&& fold = {},
                                    const LoopOptions& options = {}) {
        return Arena::current().parallel_reduce(n, block, std::move(init), std::forward<Map>(map),
                                                std::forward<Fold>(fold), options);
    }

    /// One `T` per thread of an arena, each on cache lines of its own: the scratch memory of a loop, indexed by
    /// `Block::worker`. What it holds after a loop depends on which thread ran what: never reduce over it. A nested
    /// loop needs its own.
    template<class T>
    class PerWorker {
      public:
        explicit PerWorker(const T& value = T(), const Arena& arena = Arena::current())
            : slots_(arena.threads(), Slot{value}) {}

        [[nodiscard]] T& operator[](unsigned worker) noexcept { return slots_[worker].value; }
        [[nodiscard]] const T& operator[](unsigned worker) const noexcept { return slots_[worker].value; }
        [[nodiscard]] std::size_t size() const noexcept { return slots_.size(); }

      private:
        struct alignas(128) Slot { // two lines: the processor fetches them in pairs
            T value;
        };
        std::vector<Slot> slots_;
    };

} // namespace vx
