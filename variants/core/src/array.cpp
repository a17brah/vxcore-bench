// The named span kernels and reductions of <vx/array.hpp>. Built with vx_multiversion: one body per target, each
// `vx::map`, `vx::sum` or `vx::moments` over the batch function of that target.

#include "vx/array.hpp"

#include "vx/kernel.hpp"
#include "vx/map.hpp"
#include "vx/math.hpp"
#include "vx/math/black.hpp"
#include "vx/math/interp.hpp"
#include "vx/reduce.hpp"
#include "vx/simd/batch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <type_traits>

namespace {

    // The functions as objects, outside namespace vx: there an unqualified `sqrt` would find vx::array::sqrt (or the
    // kernel object of that name) before the batch's hidden friend.
#define VX_ARRAY_MATH_FN(name)                                                                                         \
    struct name##_fn {                                                                                                 \
        template<class V>                                                                                              \
        VX_INLINE V operator()(const V& x) const noexcept {                                                            \
            return vx::math::name(x);                                                                                  \
        }                                                                                                              \
    };
    VX_MATH_UNARY_FUNCTIONS(VX_ARRAY_MATH_FN)
#undef VX_ARRAY_MATH_FN

    struct sqrt_fn {
        template<class V>
        VX_INLINE V operator()(const V& x) const noexcept {
            return sqrt(x);
        }
    };
    struct abs_fn {
        template<class V>
        VX_INLINE V operator()(const V& x) const noexcept {
            return abs(x);
        }
    };

    std::span<const double> in_span(const double* p, std::size_t n) noexcept { return {p, n}; }
    std::span<double> out_span(double* p, std::size_t n) noexcept { return {p, n}; }

    /// One Neumaier step: adds `t` to the running sum `s` and its correction `c`, on batches.
    template<class V>
    VX_INLINE void neumaier(V& s, V& c, const V& t) noexcept {
        const V sum = s + t;
        c = c + select(abs(s) >= abs(t), (s - sum) + t, (t - sum) + s);
        s = sum;
    }

    /// The same step on doubles.
    VX_INLINE void neumaier(double& s, double& c, double t) noexcept {
        const double sum = s + t;
        c = c + (std::fabs(s) >= std::fabs(t) ? (s - sum) + t : (t - sum) + s);
        s = sum;
    }

    /// The stripes of the compensated sums: element `i` goes to stripe `i % k_stripes`, whatever the width.
    constexpr std::size_t k_stripes = 16;

    /// `sum_compensated(a)`, or with `Dot` `dot_compensated(a, b)` (see <vx/array.hpp>).
    template<bool Dot>
    double compensated_sum(const double* a, const double* b, std::size_t n) noexcept {
        using V = ::vx::Batch<double>;
        constexpr std::size_t L = V::lanes;
        constexpr std::size_t B = k_stripes / L;
        static_assert(k_stripes % L == 0);
        V s[B], c[B];
        std::size_t i = 0;
        for (; i + k_stripes <= n; i += k_stripes) {
            for (std::size_t k = 0; k < B; ++k) {
                const V x = V::load(a + i + k * L);
                if constexpr (Dot) {
                    const V y = V::load(b + i + k * L);
                    const V p = x * y;
                    neumaier(s[k], c[k], p);
                    c[k] = c[k] + fma(x, y, -p);
                } else {
                    neumaier(s[k], c[k], x);
                }
            }
        }
        alignas(64) double ss[k_stripes], cs[k_stripes];
        for (std::size_t k = 0; k < B; ++k) {
            s[k].store_aligned(ss + k * L);
            c[k].store_aligned(cs + k * L);
        }
        for (std::size_t j = 0; i < n; ++i, ++j) { // the last elements, in stripes 0, 1, ...
            if constexpr (Dot) {
                const double p = a[i] * b[i];
                neumaier(ss[j], cs[j], p);
                cs[j] = cs[j] + std::fma(a[i], b[i], -p);
            } else {
                neumaier(ss[j], cs[j], a[i]);
            }
        }
        double rs = 0.0, rc = 0.0;
        for (std::size_t j = 0; j < k_stripes; ++j) {
            neumaier(rs, rc, ss[j]);
        }
        for (std::size_t j = 0; j < k_stripes; ++j) {
            neumaier(rs, rc, cs[j]);
        }
        return rs + rc;
    }

    /// `argmax` with `Max`, else `argmin` (see <vx/array.hpp>), for `n >= 1`. Each lane keeps the first best element
    /// of the indices it sees (a NaN beats any number and is never replaced); the lanes are then merged by value, the
    /// smaller index winning a tie, which gives the first best element of the span on every width.
    template<bool Max>
    std::size_t arg_extreme(const double* x, std::size_t n) noexcept {
        // Four registers per step: the chain through `best` is a compare and a blend, latency-bound on one register
        // (AVX2, 4096 elements: 0.58 ns per element on one register, 0.33 on two, 0.24 on four).
        using V = ::vx::Batch<double, ::vx::abi::Pair<::vx::abi::Pair<::vx::abi::Native>>>;
        using M = V::mask_type;
        constexpr std::size_t L = V::lanes;
        // `x` replaces `best` when it is better or NaN, unless `best` is NaN: !(x >= best) for the minimum.
        const auto replaces = [](const V& v, const V& best) {
            if constexpr (Max) {
                return !(v <= best) && best == best;
            } else {
                return !(v >= best) && best == best;
            }
        };
        const V step(static_cast<double>(L));
        V index = V::iota();
        V best = V::load_first(x, std::min(L, n));
        V best_index = index;
        std::size_t i = L;
        for (; i + L <= n; i += L) {
            index = index + step;
            const V v = V::load(x + i);
            const M take = replaces(v, best);
            best = select(take, v, best);
            best_index = select(take, index, best_index);
        }
        if (i < n) {
            index = index + step;
            const V v = V::load_first(x + i, n - i);
            const M take = replaces(v, best) && M::first(n - i);
            best = select(take, v, best);
            best_index = select(take, index, best_index);
        }
        alignas(64) double bv[L], bi[L];
        best.store_aligned(bv);
        best_index.store_aligned(bi);
        std::size_t r = 0; // lane 0 always holds a valid element
        for (std::size_t l = 1; l < std::min(L, n); ++l) {
            const bool nan_l = bv[l] != bv[l], nan_r = bv[r] != bv[r];
            bool better;
            if (nan_l || nan_r) {
                better = nan_l && (!nan_r || bi[l] < bi[r]);
            } else if (bv[l] == bv[r]) {
                better = bi[l] < bi[r];
            } else {
                better = Max ? bv[l] > bv[r] : bv[l] < bv[r];
            }
            if (better) {
                r = l;
            }
        }
        return static_cast<std::size_t>(bi[r]);
    }

    // Implied volatility by branch. A chunk of at most k_black_chunk elements is solved on the stack: each element is
    // classified by the branch of Let's Be Rational it takes (lbr_classify), the chunk is counting-sorted by branch
    // with every branch starting on a batch boundary, each branch runs as whole batches through its entry point
    // (lbr_solve_branch, which skips the region tests), and the results go back to their places. A branch's last
    // batch is filled up with copies of its first element, so every lane takes the branch's path. An element gets the
    // bits of the call on one double: the entry point is what that call runs, and no lane depends on its neighbours.
    namespace lbr = ::vx::math::detail;

    constexpr std::size_t k_black_chunk = 256;
    constexpr std::size_t k_black_buckets = 8;

    // The batch of the span kernels: two native registers per step on a wide target, whose independent chains hide the
    // latency of the long serial solver (Pair<A> gives the bits of A); one double on the scalar target.
    using BlackBatch = std::conditional_t<::vx::Batch<double>::lanes == 1, ::vx::Batch<double>,
                                          ::vx::Batch<double, ::vx::abi::Pair<::vx::abi::Native>>>;

    // Solves s[i] = lets_be_rational_otm(beta[i], theta_x[i]) for i < n <= k_black_chunk.
    template<class V>
    void lets_be_rational_chunk(const double* beta, const double* theta_x, double* s, std::size_t n) noexcept {
        constexpr std::size_t L = V::lanes;
        if constexpr (L == 1) {
            for (std::size_t i = 0; i < n; ++i) {
                s[i] = lbr::lets_be_rational_otm(beta[i], theta_x[i]);
            }
        } else {
            constexpr std::size_t nb = lbr::k_lbr_branches;
            constexpr std::size_t cap = k_black_chunk + nb * L; // room for the padding of every branch
            constexpr std::size_t al = V::alignment;
            alignas(al) double branch[k_black_chunk + L];
            alignas(al) double b_max[k_black_chunk + L], sqrt_ax[k_black_chunk + L], ome[k_black_chunk + L],
                b_lu[k_black_chunk + L];
            alignas(al) double sb[cap], stx[cap], sbm[cap], ssa[cap], som[cap], sblu[cap], sout[cap];
            std::uint16_t where[cap];
            std::uint8_t key[k_black_chunk];

            for (std::size_t i = 0; i < n; i += L) {
                const std::size_t m = n - i < L ? n - i : L;
                lbr::LbrSetup<V> st;
                const V br = lbr::lbr_classify(V::load_first(beta + i, m), V::load_first(theta_x + i, m), st);
                br.store_aligned(branch + i);
                st.b_max.store_aligned(b_max + i);
                st.sqrt_ax.store_aligned(sqrt_ax + i);
                st.ome.store_aligned(ome + i);
                st.b_lu.store_aligned(b_lu + i);
            }

            // The sort key: the branch, then the binary order of magnitude of beta / b_max (8 buckets: 2^0, 2^-1,
            // 2^-2..2^-3, ..., below 2^-63), so that a batch also tends to share the regions of its iterations.
            std::size_t count[nb * k_black_buckets] = {};
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t bits = std::bit_cast<std::uint64_t>(beta[i] / b_max[i]);
                const std::int64_t e = 1023 - static_cast<std::int64_t>((bits >> 52) & 0x7ff);
                const std::size_t bucket = std::min<std::size_t>(
                    k_black_buckets - 1,
                    static_cast<std::size_t>(std::bit_width(static_cast<std::uint64_t>(e < 0 ? 0 : e))));
                key[i] = static_cast<std::uint8_t>(static_cast<std::size_t>(branch[i]) * k_black_buckets + bucket);
                ++count[key[i]];
            }
            // Every branch starts on a batch boundary; its buckets follow one another.
            std::size_t start[nb + 1], filled[nb], next[nb * k_black_buckets];
            start[0] = 0;
            for (std::size_t b = 0; b < nb; ++b) {
                std::size_t p = start[b];
                for (std::size_t k = b * k_black_buckets; k < (b + 1) * k_black_buckets; ++k) {
                    next[k] = p;
                    p += count[k];
                }
                filled[b] = p;
                start[b + 1] = start[b] + (p - start[b] + L - 1) / L * L;
            }
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t p = next[key[i]]++;
                where[p] = static_cast<std::uint16_t>(i);
                sb[p] = beta[i];
                stx[p] = theta_x[i];
                sbm[p] = b_max[i];
                ssa[p] = sqrt_ax[i];
                som[p] = ome[i];
                sblu[p] = b_lu[i];
            }
            for (std::size_t b = 0; b < nb; ++b) {
                for (std::size_t p = filled[b]; p < start[b + 1]; ++p) {
                    const std::size_t f = start[b];
                    sb[p] = sb[f];
                    stx[p] = stx[f];
                    sbm[p] = sbm[f];
                    ssa[p] = ssa[f];
                    som[p] = som[f];
                    sblu[p] = sblu[f];
                }
            }

            auto solve = [&]<lbr::LbrBranch Br>() {
                const std::size_t b = static_cast<std::size_t>(Br);
                for (std::size_t p = start[b]; p < start[b + 1]; p += L) {
                    const lbr::LbrSetup<V> st{V::load_aligned(sbm + p), V::load_aligned(ssa + p),
                                              V::load_aligned(som + p), V::load_aligned(sblu + p)};
                    lbr::lbr_solve_branch<Br>(V::load_aligned(sb + p), V::load_aligned(stx + p), st)
                        .store_aligned(sout + p);
                }
            };
            solve.template operator()<lbr::LbrBranch::lowest>();
            solve.template operator()<lbr::LbrBranch::lower_middle>();
            solve.template operator()<lbr::LbrBranch::upper_middle>();
            solve.template operator()<lbr::LbrBranch::highest>();
            solve.template operator()<lbr::LbrBranch::special>();

            for (std::size_t b = 0; b < nb; ++b) {
                for (std::size_t p = start[b]; p < filled[b]; ++p) {
                    s[where[p]] = sout[p];
                }
            }
        }
    }

    // out[i] = normalised_implied_black_volatility(beta[i], x[i], q[i]), a chunk at a time.
    template<class V>
    void normalised_implied_black_volatility_span(const double* beta, const double* x, const double* q, double* out,
                                                  std::size_t n) noexcept {
        constexpr std::size_t L = V::lanes;
        alignas(V::alignment) double b_otm[k_black_chunk], tx[k_black_chunk], s[k_black_chunk];
        for (std::size_t c = 0; c < n; c += k_black_chunk) {
            const std::size_t m = n - c < k_black_chunk ? n - c : k_black_chunk;
            for (std::size_t i = 0; i < m; i += L) {
                const std::size_t k = m - i < L ? m - i : L;
                const V xv = V::load_first(x + c + i, k);
                const V theta = select(V::load_first(q + c + i, k) < V(0.0), -xv, xv);
                (V::load_first(beta + c + i, k) - lbr::normalised_intrinsic(theta)).store_first(b_otm + i, k);
                (-abs(xv)).store_first(tx + i, k);
            }
            lets_be_rational_chunk<V>(b_otm, tx, s, m);
            for (std::size_t i = 0; i < m; ++i) {
                out[c + i] = s[i];
            }
        }
    }

    // out[i] = implied_black_volatility(price[i], forward[i], strike[i], t[i], q[i]), a chunk at a time.
    template<class V>
    void implied_black_volatility_span(const double* price, const double* forward, const double* strike,
                                       const double* t, const double* q, double* out, std::size_t n) noexcept {
        constexpr std::size_t L = V::lanes;
        alignas(V::alignment) double beta[k_black_chunk], tx[k_black_chunk], above[k_black_chunk], s[k_black_chunk];
        for (std::size_t c = 0; c < n; c += k_black_chunk) {
            const std::size_t m = n - c < k_black_chunk ? n - c : k_black_chunk;
            for (std::size_t i = 0; i < m; i += L) {
                const std::size_t k = m - i < L ? m - i : L;
                V b, theta_x;
                ::vx::MaskOf<V> ab;
                lbr::implied_black_inputs(V::load_first(price + c + i, k), V::load_first(forward + c + i, k),
                                          V::load_first(strike + c + i, k), V::load_first(q + c + i, k), b, theta_x,
                                          ab);
                b.store_first(beta + i, k);
                theta_x.store_first(tx + i, k);
                select(ab, V(1.0), V(0.0)).store_first(above + i, k);
            }
            lets_be_rational_chunk<V>(beta, tx, s, m);
            for (std::size_t i = 0; i < m; i += L) {
                const std::size_t k = m - i < L ? m - i : L;
                const V sv = V::load_first(s + i, k);
                lbr::implied_black_volatility_from_normalised(sv, V::load_first(t + c + i, k),
                                                              V::load_first(above + i, k) != V(0.0))
                    .store_first(out + c + i, k);
            }
        }
    }

    // Interpolation. `c` is the plain data of a curve; its axis and degree are run-time values, so each kernel picks
    // the one of the six `CurveView`s (uniform or sorted, degree 0, 1 or 3) once and runs it over the whole span.
    template<class F>
    void with_curve(const ::vx::interpolation::CurveData& c, F&& f) {
        using ::vx::interpolation::AxisKind;
        using namespace ::vx::math::interp;
        const bool uniform = c.axis.kind == AxisKind::uniform;
        switch (c.degree) {
        case 0:
            if (uniform) {
                f(CurveView<UniformAxis, 0>(c));
            } else {
                f(CurveView<SortedAxis, 0>(c));
            }
            break;
        case 1:
            if (uniform) {
                f(CurveView<UniformAxis, 1>(c));
            } else {
                f(CurveView<SortedAxis, 1>(c));
            }
            break;
        case 3:
            if (uniform) {
                f(CurveView<UniformAxis, 3>(c));
            } else {
                f(CurveView<SortedAxis, 3>(c));
            }
            break;
        default:
            std::abort(); // no curve of another degree exists
        }
    }

    /// The ABI the interpolation kernels run a curve at. A uniform axis is arithmetic and a few gathers: the native
    /// width. A sorted axis is a chain of dependent gathers (one per step of the binary search), which one batch cannot
    /// keep busy: four independent batches in flight make it 2.5 to 3 times as fast on the development CPU
    /// (tools/interp_bench.cpp, n = 16 to 1024), and a lane's result does not depend on the width.
    template<class View>
    using InterpAbi = std::conditional_t<std::is_same_v<typename View::axis_type, ::vx::math::interp::UniformAxis>,
                                         ::vx::abi::Native, ::vx::abi::Pair<::vx::abi::Pair<::vx::abi::Native>>>;

} // namespace

namespace vx::array::kernels {

#define VX_ARRAY_KERNEL_UNARY(name)                                                                                    \
    VX_KERNEL(void, name, (const double* in, double* out, std::size_t n)) {                                            \
        ::vx::map(out_span(out, n), name##_fn{}, in_span(in, n));                                                      \
    }
    VX_ARRAY_UNARY_FUNCTIONS(VX_ARRAY_KERNEL_UNARY)
#undef VX_ARRAY_KERNEL_UNARY

    VX_KERNEL(void, pow, (const double* base, const double* expo, double* out, std::size_t n)) {
        ::vx::map(
            out_span(out, n), [](const auto& b, const auto& e) { return ::vx::math::pow(b, e); }, in_span(base, n),
            in_span(expo, n));
    }

    VX_KERNEL(void, bivariate_normal_cdf,
              (const double* x, const double* y, const double* rho, double* out, std::size_t n)) {
        ::vx::map(
            out_span(out, n),
            [](const auto& a, const auto& b, const auto& r) { return ::vx::math::bivariate_normal_cdf(a, b, r); },
            in_span(x, n), in_span(y, n), in_span(rho, n));
    }

    VX_KERNEL(void, interpolate,
              (const ::vx::interpolation::CurveData& curve, const double* x, double* out, std::size_t n)) {
        with_curve(curve, [&](const auto& view) {
            using Abi = InterpAbi<std::decay_t<decltype(view)>>;
            ::vx::map<Abi>(out_span(out, n), [&view](const auto& xv) { return view(xv); }, in_span(x, n));
        });
    }

    VX_KERNEL(void, interpolate_with_slope,
              (const ::vx::interpolation::CurveData& curve, const double* x, double* value, double* slope,
               std::size_t n)) {
        with_curve(curve, [&](const auto& view) {
            using V = ::vx::Batch<double, InterpAbi<std::decay_t<decltype(view)>>>;
            constexpr std::size_t L = V::lanes;
            std::size_t i = 0;
            for (; i + L <= n; i += L) {
                const auto j = view.value_and_slope(V::load(x + i));
                j.value.store(value + i);
                j.slope.store(slope + i);
            }
            if (i < n) {
                const auto j = view.value_and_slope(V::load_first(x + i, n - i));
                j.value.store_first(value + i, n - i);
                j.slope.store_first(slope + i, n - i);
            }
        });
    }

    VX_KERNEL(void, interpolate_adjoint,
              (const ::vx::interpolation::CurveData& curve, const double* x, const double* fbar, double* cbar,
               std::size_t n)) {
        with_curve(curve, [&](const auto& view) {
            using V = ::vx::Batch<double, InterpAbi<std::decay_t<decltype(view)>>>;
            constexpr std::size_t L = V::lanes;
            std::size_t i = 0;
            for (; i + L <= n; i += L) {
                view.adjoint(V::load(x + i), V::load(fbar + i), cbar);
            }
            for (; i < n; ++i) {
                view.adjoint(x[i], fbar[i], cbar); // the last elements one by one: no padded lanes to add
            }
        });
    }

    VX_KERNEL(void, axpy, (double a, const double* x, double* y, std::size_t n)) {
        using V = ::vx::Batch<double>;
        const V av(a);
        ::vx::map(
            out_span(y, n), [av](const V& xv, const V& yv) { return fma(av, xv, yv); }, in_span(x, n), in_span(y, n));
    }

    VX_KERNEL(void, scale, (double a, double* x, std::size_t n)) {
        using V = ::vx::Batch<double>;
        const V av(a);
        ::vx::map(out_span(x, n), [av](const V& xv) { return av * xv; }, in_span(x, n));
    }

    VX_KERNEL(void, clamp, (const double* in, double lo, double hi, double* out, std::size_t n)) {
        using V = ::vx::Batch<double>;
        const V lv(lo), hv(hi);
        // x86 min/max give their second operand when either is NaN: max(lo, x) and min(hi, .) keep a NaN `x`.
        ::vx::map(out_span(out, n), [lv, hv](const V& x) { return min(hv, max(lv, x)); }, in_span(in, n));
    }

    // Reductions.

    VX_KERNEL(double, sum, (const double* x, std::size_t n)) {
        return ::vx::sum([](const auto& v) { return v; }, in_span(x, n));
    }

    VX_KERNEL(double, dot, (const double* a, const double* b, std::size_t n)) {
        return ::vx::sum([](const auto& u, const auto& v) { return u * v; }, in_span(a, n), in_span(b, n));
    }

    VX_KERNEL(double, sum_squares, (const double* x, std::size_t n)) {
        return ::vx::sum([](const auto& v) { return v * v; }, in_span(x, n));
    }

    VX_KERNEL(double, sum_squared_deviations, (const double* x, double c, std::size_t n)) {
        using V = ::vx::Batch<double>;
        const V cv(c);
        return ::vx::sum(
            [cv](const V& v) {
                const V d = v - cv;
                return d * d;
            },
            in_span(x, n));
    }

    VX_KERNEL(double, sum_cross_deviations, (const double* x, double cx, const double* y, double cy, std::size_t n)) {
        using V = ::vx::Batch<double>;
        const V xc(cx), yc(cy);
        return ::vx::sum([xc, yc](const V& u, const V& v) { return (u - xc) * (v - yc); }, in_span(x, n),
                         in_span(y, n));
    }

    VX_KERNEL(::vx::Moments, moments, (const double* x, std::size_t n)) {
        return ::vx::moments([](const auto& v) { return v; }, in_span(x, n));
    }

    VX_KERNEL(double, sum_compensated, (const double* x, std::size_t n)) {
        return compensated_sum<false>(x, nullptr, n);
    }

    VX_KERNEL(double, dot_compensated, (const double* a, const double* b, std::size_t n)) {
        return compensated_sum<true>(a, b, n);
    }

    VX_KERNEL(std::size_t, argmin, (const double* x, std::size_t n)) { return arg_extreme<false>(x, n); }

    VX_KERNEL(std::size_t, argmax, (const double* x, std::size_t n)) { return arg_extreme<true>(x, n); }

    VX_KERNEL(void, cumsum, (const double* in, double* out, std::size_t n)) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += in[i];
            out[i] = acc;
        }
    }

    VX_KERNEL(double, logsumexp, (const double* x, std::size_t n)) {
        if (n == 0) {
            return -std::numeric_limits<double>::infinity();
        }
        const double m = x[arg_extreme<true>(x, n)];
        if (!std::isfinite(m)) {
            return m;
        }
        using V = ::vx::Batch<double>;
        const V mv(m);
        const double s = ::vx::sum([mv](const V& v) { return ::vx::math::exp(v - mv); }, in_span(x, n));
        return m + ::vx::math::log(s);
    }

    VX_KERNEL(void, softmax, (const double* in, double* out, std::size_t n)) {
        if (n == 0) {
            return;
        }
        const double m = in[arg_extreme<true>(in, n)];
        using V = ::vx::Batch<double>;
        const V mv(m);
        const double z =
            ::vx::map_sum(out_span(out, n), [mv](const V& v) { return ::vx::math::exp(v - mv); }, in_span(in, n));
        const V r(1.0 / z);
        ::vx::map(out_span(out, n), [r](const V& v) { return v * r; }, in_span(out, n));
    }

    VX_KERNEL(void, normalised_implied_black_volatility,
              (const double* beta, const double* x, const double* q, double* out, std::size_t n)) {
        normalised_implied_black_volatility_span<BlackBatch>(beta, x, q, out, n);
    }

    VX_KERNEL(void, implied_black_volatility,
              (const double* price, const double* forward, const double* strike, const double* t, const double* q,
               double* out, std::size_t n)) {
        implied_black_volatility_span<BlackBatch>(price, forward, strike, t, q, out, n);
    }

} // namespace vx::array::kernels
