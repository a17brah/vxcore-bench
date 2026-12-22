#pragma once

/// Where a query falls: the axes of the interpolation curves (<vx/math/interp.hpp>).
///
/// An axis with n knots cuts the line into n + 1 cells: cell 0 is the left tail, cells 1 .. n - 1 are the cells between
/// consecutive knots (cell k lies between knot k - 1 and knot k) and cell n is the right tail. `locate(x)` gives the
/// cell of a query and its local coordinate `t = (x - origin) * inv_h`: in [0, 1) inside a cell, unbounded in the
/// tails. What a cell evaluates is not the axis's business (see `Curve`): the tails are cells like the others, so a
/// query takes the same instructions wherever it falls.
///
/// A query exactly on knot i belongs to the cell on its right (`Tie::right`, the default: the cell is half-open on the
/// right, `[x_{i}, x_{i+1})`) or to the one on its left (`Tie::left`). It matters only for a step function. A sorted
/// axis compares with the knots themselves, so the rule is exact for every double. A uniform axis cuts where
/// `(x - x0) * inv_dx` crosses an integer in floating point (one multiplication, no search), so a query within a few
/// ulp of a knot may land on either side of it, and exactly on a knot only if that arithmetic is exact (a dyadic grid,
/// say). A linear or cubic curve is continuous there, so nothing shows; a step puts its jump within a few ulp of the
/// knot. Use a sorted axis when a step must jump exactly at the knots.
///
/// Queries that are not finite need no special case: a NaN lands in cell 0 with a NaN `t`, so its result is NaN and no
/// table is read out of range; +inf lands in the right tail and -inf in the left one, with `t` clamped to the largest
/// finite double (so that a flat tail, whose higher coefficients are zero, still gives its value there: `inf * 0` would
/// be NaN).
///
/// `locate` is written once over `vx::Real`: on a batch it is branch free (the cell of a uniform axis by arithmetic,
/// that of a sorted axis by a binary search of ceil(log2(n + 1)) gathers over an array padded with +inf), and every
/// lane gives the index and the bits of `t` of the `double` call.

#include "vx/base/error.hpp"
#include "vx/math/interp/data.hpp"
#include "vx/simd/batch.hpp"
#include "vx/simd/real.hpp"

#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

VX_TARGET_BEGIN
namespace math::interp {

    /// Which cell a query exactly on a knot belongs to.
    enum class Tie { right, left };

    namespace detail {
        template<class R>
        struct IndexOfImpl;
        template<>
        struct IndexOfImpl<double> {
            using type = std::int64_t;
        };
        template<class Abi>
        struct IndexOfImpl<Batch<double, Abi>> {
            using type = Batch<std::int64_t, Abi>;
        };
    } // namespace detail

    /// The type of a cell number for a query of type `R`: `std::int64_t`, or a batch of them.
    template<Real R>
    using IndexOf = typename detail::IndexOfImpl<R>::type;

    /// A query's cell, its local coordinate `t = (x - origin_k) * inv_h`, and the reciprocal `inv_h` of the width that
    /// scales it (what turns a slope in `t` into a slope in `x`).
    template<Real R>
    struct Cell {
        IndexOf<R> k;
        R t;
        R inv_h;
    };

    namespace detail {

        /// A cell number from a double that holds a whole number in [0, n].
        [[nodiscard]] VX_INLINE std::int64_t to_index(double d) noexcept { return static_cast<std::int64_t>(d); }
        template<class Abi>
        [[nodiscard]] VX_INLINE Batch<std::int64_t, Abi> to_index(const Batch<double, Abi>& d) noexcept {
            return convert<std::int64_t>(trunc_to_index(d));
        }

        [[nodiscard]] VX_INLINE double gather_at(const double* base, std::int64_t k) noexcept { return base[k]; }
        template<class Abi>
        [[nodiscard]] VX_INLINE Batch<double, Abi> gather_at(const double* base,
                                                             const Batch<std::int64_t, Abi>& k) noexcept {
            return gather(base, k);
        }

        /// One step of the binary search: `pos + step` where `base[pos] <= xs` (`base` is the search array shifted by
        /// `step - 1`).
        [[nodiscard]] VX_INLINE std::int64_t search_step(const double* base, std::int64_t pos, std::size_t step,
                                                         double xs) noexcept {
            // A mask by arithmetic, not `?:`: GCC turns the conditional into a jump, which mispredicts about half the
            // time on random queries.
            const std::int64_t le = -static_cast<std::int64_t>(base[pos] <= xs);
            return pos + (le & static_cast<std::int64_t>(step));
        }
        template<class Abi>
        [[nodiscard]] VX_INLINE Batch<std::int64_t, Abi>
        search_step(const double* base, const Batch<std::int64_t, Abi>& pos, std::size_t step,
                    const Batch<double, Abi>& xs) noexcept {
            const auto le = gather(base, pos) <= xs;
            return select(le, pos + Batch<std::int64_t, Abi>(static_cast<std::int64_t>(step)), pos);
        }

        inline constexpr double k_largest = std::numeric_limits<double>::max();

        /// `t` clamped to the finite doubles; a NaN stays NaN (`min` and `max` return their second operand when either
        /// is NaN).
        template<Real R>
        [[nodiscard]] VX_INLINE R clamp_finite(R t) noexcept {
            return max(R(-k_largest), min(R(k_largest), t));
        }

        /// The cell of `x` on a uniform axis. With `u = (x - x0) / dx`, the right tie gives cell `floor(u) + 1` and the
        /// left tie `ceil(u) = -floor(-u)`, both clamped to [0, n]; `lo` and `hi` clamp `u` first (a NaN goes to `lo`,
        /// which is cell 0 for both ties), so that no cell number is out of range. The origin of the cell is
        /// `x0 + i * dx` for its left knot i (the product and the sum each rounded: Vector's knot position).
        template<Real R>
        [[nodiscard]] VX_INLINE Cell<R> locate_uniform(const interpolation::AxisData& d, R x) noexcept {
            const R u = (x - R(d.x0)) * R(d.inv_dx);
            const R uc = min(max(u, R(d.lo)), R(d.hi));
            const R f = floor(R(d.sign) * uc);
            const R k = fma(R(d.sign), f, R(d.bias));
            const R i = max(fma(R(d.sign), f, R(d.bias - 1.0)), R(0.0));
            const R origin = R(d.x0) + i * R(d.dx);
            return {to_index(k), clamp_finite((x - origin) * R(d.inv_dx)), R(d.inv_dx)};
        }

        /// The cell of `x` on a sorted axis: the number of knots that are `<= x` (`< x` for the left tie, whose search
        /// array holds the successors of the knots). `xs` is `x` limited to the finite doubles so that the padding,
        /// +inf, never counts; a NaN compares false everywhere and gives cell 0.
        template<Real R>
        [[nodiscard]] VX_INLINE Cell<R> locate_sorted(const interpolation::AxisData& d, R x) noexcept {
            const R xs = min(R(k_largest), x);
            IndexOf<R> pos = IndexOf<R>(std::int64_t{0});
            for (std::size_t step = d.padded >> 1; step != 0; step >>= 1) {
                pos = search_step(d.search + (step - 1), pos, step, xs);
            }
            const R origin = gather_at(d.origin, pos);
            const R inv_h = gather_at(d.inv_h, pos);
            return {pos, clamp_finite((x - origin) * inv_h), inv_h};
        }

        [[nodiscard]] inline bool usable_knot(double x) noexcept { return std::isfinite(x) && std::abs(x) <= 0x1p1000; }

    } // namespace detail

    /// An axis whose knots are `x0 + i * dx`, i < n. A cell takes O(1) arithmetic and no gather. Knots must be finite
    /// and `dx` positive and finite, or the constructor throws `vx::Error` `argument.invalid`; n = 0 throws
    /// `array.empty`.
    class UniformAxis {
      public:
        static constexpr interpolation::AxisKind kind = interpolation::AxisKind::uniform;

        UniformAxis(double x0, double dx, std::size_t n, Tie tie = Tie::right) {
            if (n == 0) {
                errors::throw_empty("vx::math::interp::UniformAxis");
            }
            if (!(std::isfinite(x0) && std::isfinite(dx) && dx > 0.0 && std::isfinite(dx * static_cast<double>(n)))) {
                errors::throw_invalid("vx::math::interp::UniformAxis",
                                      "x0 and dx must be finite, dx positive, and the knot x0 + n dx finite");
            }
            d_.kind = kind;
            d_.n = n;
            d_.x0 = x0;
            d_.dx = dx;
            d_.inv_dx = 1.0 / dx;
            tie_ = tie;
            const double nd = static_cast<double>(n);
            if (tie == Tie::right) { // cell floor(u) + 1, u in [-1, n - 1]
                d_.sign = 1.0;
                d_.bias = 1.0;
                d_.lo = -1.0;
                d_.hi = nd - 1.0;
            } else { // cell ceil(u) = -floor(-u), u in [0, n]
                d_.sign = -1.0;
                d_.bias = 0.0;
                d_.lo = 0.0;
                d_.hi = nd;
            }
        }

        /// The axis with n knots from `lo` to `hi` (`dx = (hi - lo) / (n - 1)`, Vector's `make_uniform_grid`); one knot
        /// gives `dx = 1`.
        [[nodiscard]] static UniformAxis from_range(double lo, double hi, std::size_t n, Tie tie = Tie::right) {
            return UniformAxis(lo, n > 1 ? (hi - lo) / static_cast<double>(n - 1) : 1.0, n, tie);
        }

        [[nodiscard]] std::size_t size() const noexcept { return d_.n; }
        /// Knot i, `x0 + i * dx` (the product and the sum each rounded).
        [[nodiscard]] double knot(std::size_t i) const noexcept { return d_.x0 + static_cast<double>(i) * d_.dx; }
        [[nodiscard]] double x0() const noexcept { return d_.x0; }
        [[nodiscard]] double dx() const noexcept { return d_.dx; }
        [[nodiscard]] Tie tie() const noexcept { return tie_; }
        /// The width that scales the local coordinate of cell k (0 <= k <= n): `dx` for every cell, tails included.
        [[nodiscard]] double width(std::size_t) const noexcept { return d_.dx; }
        /// The same knots with another tie rule.
        [[nodiscard]] UniformAxis with_tie(Tie tie) const { return UniformAxis(d_.x0, d_.dx, d_.n, tie); }
        [[nodiscard]] interpolation::AxisData data() const noexcept { return d_; }

        template<Real R>
        [[nodiscard]] Cell<R> locate(R x) const noexcept {
            return detail::locate_uniform(d_, x);
        }
        template<Real R>
        [[nodiscard]] VX_INLINE static Cell<R> locate_in(const interpolation::AxisData& d, R x) noexcept {
            return detail::locate_uniform(d, x);
        }

      private:
        interpolation::AxisData d_{};
        Tie tie_ = Tie::right;
    };

    /// An axis of strictly increasing knots, owned, immutable once built, and shared by its copies (a copy is a
    /// reference count: curves over the same knots share them; `data()` stays valid while any copy lives). A batch of
    /// queries finds its cells by a binary search of ceil(log2(n + 1)) steps, one gather each, over the knots padded
    /// with +inf to a power of two (no step needs a bound check); the origin and the reciprocal width of each cell are
    /// two more gathers.
    ///
    /// The constructor throws `array.empty` for no knots and `argument.invalid` (naming the first knot that breaks the
    /// rule) for a knot that is not finite, has magnitude above 2^1000, or does not exceed its predecessor.
    class SortedAxis {
      public:
        static constexpr interpolation::AxisKind kind = interpolation::AxisKind::sorted;

        explicit SortedAxis(std::span<const double> knots, Tie tie = Tie::right) : tie_(tie) {
            const std::size_t n = knots.size();
            if (n == 0) {
                errors::throw_empty("vx::math::interp::SortedAxis");
            }
            for (std::size_t i = 0; i < n; ++i) {
                const double h = i == 0 ? 1.0 : knots[i] - knots[i - 1];
                if (!(detail::usable_knot(knots[i]) && h > 0.0 && std::isfinite(h))) {
                    errors::throw_invalid("vx::math::interp::SortedAxis",
                                          "the knots must be finite, at most 2^1000 in magnitude and strictly "
                                          "increasing",
                                          i);
                }
            }
            n_ = n;
            padded_ = std::bit_ceil(n + 1);
            // One block, written here and never again: knots (n), search (padded), width, origin, inv_h (n + 1 each).
            // Copies of the axis share it, so a copy is a reference count and the pointers of `data()` stay valid in
            // every copy, and after a move, for as long as one owner lives.
            const std::shared_ptr<double[]> block = std::make_shared_for_overwrite<double[]>(n + padded_ + 3 * (n + 1));
            double* knot = block.get();
            double* search = knot + n;
            double* width = search + padded_;
            double* origin = width + (n + 1);
            double* inv_h = origin + (n + 1);
            for (std::size_t i = 0; i < n; ++i) {
                knot[i] = knots[i];
            }
            for (std::size_t i = 0; i < padded_; ++i) {
                search[i] = std::numeric_limits<double>::infinity();
            }
            for (std::size_t i = 0; i < n; ++i) {
                search[i] =
                    tie == Tie::right ? knot[i] : std::nextafter(knot[i], std::numeric_limits<double>::infinity());
            }
            for (std::size_t k = 0; k <= n; ++k) {
                width[k] = 1.0;
                origin[k] = knot[0];
                inv_h[k] = 1.0;
            }
            for (std::size_t k = 1; k < n; ++k) {
                width[k] = knot[k] - knot[k - 1];
                origin[k] = knot[k - 1];
                inv_h[k] = 1.0 / width[k];
            }
            if (n >= 2) { // the tails scale like the cell they continue
                width[0] = width[1];
                inv_h[0] = inv_h[1];
                width[n] = width[n - 1];
                inv_h[n] = inv_h[n - 1];
            }
            origin[n] = knot[n - 1];
            block_ = block;
        }

        [[nodiscard]] std::size_t size() const noexcept { return n_; }
        [[nodiscard]] double knot(std::size_t i) const noexcept { return block_[i]; }
        [[nodiscard]] std::span<const double> knots() const noexcept { return {block_.get(), n_}; }
        [[nodiscard]] Tie tie() const noexcept { return tie_; }
        /// The width that scales the local coordinate of cell k (0 <= k <= n): `x_k - x_{k-1}` inside, that of the end
        /// cell in a tail, 1 when there is a single knot.
        [[nodiscard]] double width(std::size_t k) const noexcept { return block_[n_ + padded_ + k]; }
        [[nodiscard]] SortedAxis with_tie(Tie tie) const { return SortedAxis(knots(), tie); }

        [[nodiscard]] interpolation::AxisData data() const noexcept {
            interpolation::AxisData d;
            d.kind = kind;
            d.n = n_;
            d.search = block_.get() + n_;
            d.origin = d.search + padded_ + (n_ + 1);
            d.inv_h = d.origin + (n_ + 1);
            d.padded = padded_;
            return d;
        }

        template<Real R>
        [[nodiscard]] Cell<R> locate(R x) const noexcept {
            return detail::locate_sorted(data(), x);
        }
        template<Real R>
        [[nodiscard]] VX_INLINE static Cell<R> locate_in(const interpolation::AxisData& d, R x) noexcept {
            return detail::locate_sorted(d, x);
        }

      private:
        std::shared_ptr<const double[]> block_; ///< shared by the copies; immutable once built
        std::size_t n_ = 0;
        std::size_t padded_ = 0;
        Tie tie_ = Tie::right;
    };

    /// What a curve needs of an axis.
    template<class A>
    concept Axis = requires(const A& a, double x, Batch<double> xb, std::size_t i, Tie tie, interpolation::AxisData d) {
        { A::kind } -> std::convertible_to<interpolation::AxisKind>;
        { a.size() } -> std::same_as<std::size_t>;
        { a.knot(i) } -> std::same_as<double>;
        { a.width(i) } -> std::same_as<double>;
        { a.tie() } -> std::same_as<Tie>;
        { a.with_tie(tie) } -> std::same_as<A>;
        { a.data() } -> std::same_as<interpolation::AxisData>;
        { a.locate(x) } -> std::same_as<Cell<double>>;
        { a.locate(xb) } -> std::same_as<Cell<Batch<double>>>;
        { A::locate_in(d, x) } -> std::same_as<Cell<double>>;
    };

} // namespace math::interp
VX_TARGET_END
