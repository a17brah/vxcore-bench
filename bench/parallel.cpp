// The overhead and the balance of parallel loops: <vx/parallel.hpp> next to oneTBB, OpenMP and Kokkos. One program per
// runtime (run.sh defines VXP_TBB, VXP_OMP or VXP_KOKKOS, or none for vxcore), so that the threads of one never spin
// beside another's. Prints the median time of a call, in ns.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

#if defined(VXP_TBB)
#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#elif defined(VXP_OMP)
#include <omp.h>
#elif defined(VXP_KOKKOS)
#include <Kokkos_Core.hpp>
#else
#include <vx/parallel.hpp>
#endif

namespace {

    using Clock = std::chrono::steady_clock;
    constexpr std::size_t k_grain = 64; ///< the least work of a cheap loop, for the runtimes that ask for it

    double now() { return std::chrono::duration<double, std::nano>(Clock::now().time_since_epoch()).count(); }

    /// The median time of `reps` calls, each after a pause of `gap_us` (busy, so that the caller's core stays awake).
    template<class F>
    double median(int reps, double gap_us, F&& call) {
        std::vector<double> t(static_cast<std::size_t>(reps));
        for (double& ns : t) {
            const double free_at = now() + 1000.0 * gap_us;
            while (gap_us > 0.0 && now() < free_at) {
            }
            const double start = now();
            call();
            ns = now() - start;
        }
        std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
        return t[t.size() / 2];
    }

    std::vector<double> x(1 << 21), y(1 << 21);

    /// About 1 ns an item.
    void light(std::size_t begin, std::size_t end) {
        const double* __restrict in = x.data();
        double* __restrict out = y.data();
        for (std::size_t i = begin; i < end; ++i) {
            out[i] = out[i] * 0.5 + std::sqrt(in[i] + 1.0);
        }
    }

    /// An item costs in proportion to its index.
    void uneven(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            double s = x[i];
            for (std::size_t k = 0; k < 4 * i; ++k) {
                s = s * 0.999 + 1e-3;
            }
            y[i] = s;
        }
    }

    double sum(std::size_t begin, std::size_t end) {
        double s = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            s += x[i];
        }
        return s;
    }

    /// Every case, on a runtime given by `loop(n, grain, body(begin, end))`, `reduce(n)` and `nested(outer, inner)`.
    template<class Loop, class Reduce, class Nested>
    void report(const char* name, unsigned threads, Loop&& loop, Reduce&& reduce, Nested&& nested) {
        std::printf("%-16s", name);
        (void)median(200, 0.0, [&] { loop(1 << 16, k_grain, light); });
        std::printf(" %7.0f", median(20000, 0.0, [&] { loop(threads, 1, [](std::size_t, std::size_t) {}); }));
        for (const std::size_t n : {64U, 512U, 2048U, 8192U, 32768U, 131072U, 1048576U}) {
            std::printf(" %8.0f", median(n > 100000 ? 400 : 4000, 0.0, [&] { loop(n, k_grain, light); }));
        }
        std::printf(" |%8.0f", median(300, 0.0, [&] { loop(2048, 8, uneven); }));
        for (const double gap : {20.0, 1000.0}) {
            std::printf(" %7.0f", median(300, gap, [&] { loop(512, k_grain, light); }));
            std::printf(" %7.0f", median(300, gap, [&] { loop(131072, k_grain, light); }));
        }
        double total = 0.0;
        std::printf(" |%8.0f", median(1000, 0.0, [&] { total += reduce(131072); }));
        std::printf(" %8.0f\n", median(300, 0.0, [&] { nested(4, 32768); }));
        if (total == 0.5) {
            std::printf("\n");
        }
    }

} // namespace

int main(int argc, char** argv) {
    const unsigned threads = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 8;
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 1e-3 * static_cast<double>(i % 1000);
    }
    if (argc > 2) { // the first program of a run prints the header
        std::printf("%u threads, median ns per call\n%-16s %7s", threads, "", "empty");
        for (const char* n : {"64", "512", "2Ki", "8Ki", "32Ki", "128Ki", "1Mi"}) {
            std::printf(" %8s", n);
        }
        std::printf(" |%8s %7s %7s %7s %7s |%8s %8s\n", "uneven", "512@20", "128K@20", "512@1m", "128K@1m", "reduce",
                    "nested");
    }

#if defined(VXP_TBB)
    const tbb::global_control limit(tbb::global_control::max_allowed_parallelism, threads);
    const auto with = [&](const char* name, auto partitioner) {
        const auto loop = [&](std::size_t n, std::size_t grain, const auto& body) {
            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(0, n, grain), [&](const auto& r) { body(r.begin(), r.end()); },
                partitioner);
        };
        report(
            name, threads, loop,
            [&](std::size_t n) {
                return tbb::parallel_reduce(
                    tbb::blocked_range<std::size_t>(0, n, 1024), 0.0,
                    [](const auto& r, double s) { return s + sum(r.begin(), r.end()); }, std::plus<>{}, partitioner);
            },
            [&](std::size_t outer, std::size_t inner) {
                loop(outer, 1, [&](std::size_t b, std::size_t e) {
                    for (; b < e; ++b) {
                        loop(inner, k_grain,
                             [&](std::size_t i, std::size_t j) { light(b * inner + i, b * inner + j); });
                    }
                });
            });
    };
    with("tbb auto", tbb::auto_partitioner{});
    with("tbb static", tbb::static_partitioner{});
#elif defined(VXP_OMP)
    omp_set_num_threads(static_cast<int>(threads));
    for (const omp_sched_t kind : {omp_sched_static, omp_sched_dynamic}) {
        omp_set_schedule(kind, kind == omp_sched_static ? 0 : 1);
        const auto loop = [](std::size_t n, std::size_t grain, const auto& body) {
            const auto blocks = static_cast<long>((n + grain - 1) / grain);
#pragma omp parallel for schedule(runtime)
            for (long b = 0; b < blocks; ++b) {
                const std::size_t begin = static_cast<std::size_t>(b) * grain;
                body(begin, std::min(n, begin + grain));
            }
        };
        report(
            kind == omp_sched_static ? "openmp static" : "openmp dynamic", threads, loop,
            [](std::size_t n) {
                double s = 0.0;
                const auto blocks = static_cast<long>((n + 1023) / 1024);
#pragma omp parallel for schedule(runtime) reduction(+ : s)
                for (long b = 0; b < blocks; ++b) {
                    const std::size_t begin = static_cast<std::size_t>(b) * 1024;
                    s += sum(begin, std::min(n, begin + 1024));
                }
                return s;
            },
            [&](std::size_t outer, std::size_t inner) { // the inner region has one thread, OpenMP's default
                loop(outer, 1, [&](std::size_t b, std::size_t) {
                    loop(inner, k_grain, [&](std::size_t i, std::size_t j) { light(b * inner + i, b * inner + j); });
                });
            });
    }
#elif defined(VXP_KOKKOS)
    Kokkos::InitArguments arguments;
    arguments.num_threads = static_cast<int>(threads);
    const Kokkos::ScopeGuard guard(arguments);
    const auto with = [&](const char* name, auto schedule) {
        using Policy = Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, decltype(schedule)>;
        const auto loop = [](std::size_t n, std::size_t grain, const auto& body) {
            const auto blocks = static_cast<long>((n + grain - 1) / grain);
            Kokkos::parallel_for(Policy(0, blocks), [&](long b) {
                const std::size_t begin = static_cast<std::size_t>(b) * grain;
                body(begin, std::min(n, begin + grain));
            });
        };
        report(
            name, threads, loop,
            [](std::size_t n) {
                double s = 0.0;
                Kokkos::parallel_reduce(
                    Policy(0, static_cast<long>((n + 1023) / 1024)),
                    [&](long b, double& part) {
                        const std::size_t begin = static_cast<std::size_t>(b) * 1024;
                        part += sum(begin, std::min(n, begin + 1024));
                    },
                    s);
                return s;
            },
            [&](std::size_t outer, std::size_t inner) { // Kokkos nests through teams only: the inner loop is serial
                loop(outer, 1, [&](std::size_t b, std::size_t) { light(b * inner, (b + 1) * inner); });
            });
    };
    with("kokkos static", Kokkos::Schedule<Kokkos::Static>{});
    with("kokkos dynamic", Kokkos::Schedule<Kokkos::Dynamic>{});
#else
    const auto serial = [](std::size_t n, std::size_t, const auto& body) { body(0, n); };
    report(
        "one thread", threads, serial, [](std::size_t n) { return sum(0, n); },
        [&](std::size_t outer, std::size_t inner) { light(0, outer * inner); });
    vx::Arena arena({.threads = threads});
    const auto loop = [&](std::size_t n, std::size_t, const auto& body) { arena.parallel_for(n, body); };
    report(
        "vxcore", threads, loop,
        [&](std::size_t n) {
            return arena.parallel_reduce(n, 1024, 0.0, [](const vx::Block& b) { return sum(b.begin, b.end); });
        },
        [&](std::size_t outer, std::size_t inner) {
            arena.parallel_for(outer, [&](std::size_t b) {
                arena.parallel_for(inner, [&](std::size_t i, std::size_t j) { light(b * inner + i, b * inner + j); });
            });
        });
#endif
    return 0;
}
