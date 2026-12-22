#pragma once

/// Span loops for code written against one batch: `map(out, fn, ins...)`, the generators `generate`, `iota` and
/// `linspace`, and the allocating `transform`.
///
///     vx::map(out, [r](const auto& t) { return vx::math::exp(-r * t); }, times);
///
/// `fn` is called on batches only. The span is cut into whole batches, and the last `n % lanes` elements go through one
/// more batch of the same type, loaded with `load_first` (the lanes past the end hold zero) and stored with
/// `store_first`. So every element takes the same instructions whatever its position and the length of the span: the
/// result for `x` is `fn(Batch(x))[0]` for any function whose lanes are independent (every function of vxcore), and
/// nothing is read or written outside the spans. `fn` must accept zero in the unused lanes of the tail; vxcore enables
/// no floating-point exception, so a zero divisor there gives an infinity that is never stored.
///
/// These are templates: they run at the width of the file that calls them. The named span kernels of
/// <vx/array.hpp> are compiled into vxcore for every target and run at the best width the CPU has.

#include "vx/base/config.hpp"
#include "vx/base/error.hpp"
#include "vx/simd/batch.hpp"

#include <concepts>
#include <cstddef>
#include <span>
#include <vector>

VX_TARGET_BEGIN

namespace detail {

    template<class V, class Fn, class... P>
    VX_INLINE void map_loop(double* out, std::size_t n, Fn& fn, const P*... in) {
        constexpr std::size_t L = V::lanes;
        std::size_t i = 0;
        for (; i + L <= n; i += L) {
            V(fn(V::load(in + i)...)).store(out + i);
        }
        if (i < n) {
            V(fn(V::load_first(in + i, n - i)...)).store_first(out + i, n - i);
        }
    }

} // namespace detail

/// `out[i] = fn(ins[i]...)` for every `i`, with `fn` called on `Batch<double, Abi>` (see the header comment for the
/// tail). Every input has `out.size()` elements, or `vx::Error` `array.size_mismatch` is thrown before anything is
/// written. An input may be the output itself; an input that overlaps the output at another offset is not supported.
template<class Abi = abi::Native, class Fn, class... In>
    requires(std::convertible_to<const In&, std::span<const double>> && ...)
void map(std::span<double> out, Fn&& fn, const In&... ins) {
    const std::size_t n = out.size();
    const std::size_t sizes[] = {std::span<const double>(ins).size()..., n};
    for (const std::size_t s : sizes) {
        if (s != n) {
            errors::throw_size_mismatch("vx::map", n, s);
        }
    }
    detail::map_loop<Batch<double, Abi>>(out.data(), n, fn, std::span<const double>(ins).data()...);
}

/// `out[i] = fn(i)`, with `fn` called on a `Batch<double, Abi>` whose lanes hold consecutive indices, as doubles (exact
/// up to 2^53). The tail is handled as in `map`: the lanes past the end hold indices `n, n + 1, ...`, never stored.
template<class Abi = abi::Native, class Fn>
void generate(std::span<double> out, Fn&& fn) {
    using V = Batch<double, Abi>;
    constexpr std::size_t L = V::lanes;
    const std::size_t n = out.size();
    const V step(static_cast<double>(L));
    V index = V::iota();
    std::size_t i = 0;
    for (; i + L <= n; i += L, index = index + step) {
        V(fn(index)).store(out.data() + i);
    }
    if (i < n) {
        V(fn(index)).store_first(out.data() + i, n - i);
    }
}

/// `out[i] = start + i * step`, the product and the sum each rounded (no fused multiply-add): the bits of that loop in
/// plain C++ on every width.
template<class Abi = abi::Native>
void iota(std::span<double> out, double start = 0.0, double step = 1.0) {
    using V = Batch<double, Abi>;
    const V s(start), d(step);
    generate<Abi>(out, [&](const V& i) { return s + i * d; });
}

/// `out[i] = lo + i * ((hi - lo) / (n - 1))` for `i < n - 1`, and `out[n - 1] = hi` exactly; one element gives `lo`.
/// The bits of that loop in plain C++ on every width (Vector's `linspace`).
template<class Abi = abi::Native>
void linspace(std::span<double> out, double lo, double hi) {
    const std::size_t n = out.size();
    if (n <= 1) {
        if (n == 1) {
            out[0] = lo;
        }
        return;
    }
    iota<Abi>(out, lo, (hi - lo) / static_cast<double>(n - 1));
    out[n - 1] = hi;
}

/// `fn` over `x` into a new vector: `map` for setup code. Hot loops write into their own buffer with `map`.
template<class Abi = abi::Native, class Fn>
[[nodiscard]] std::vector<double> transform(std::span<const double> x, Fn&& fn) {
    std::vector<double> out(x.size());
    map<Abi>(std::span<double>(out), fn, x);
    return out;
}

/// `fn(a[i], b[i])` into a new vector; `a` and `b` have the same size, or `vx::Error` `array.size_mismatch`.
template<class Abi = abi::Native, class Fn>
[[nodiscard]] std::vector<double> transform(std::span<const double> a, std::span<const double> b, Fn&& fn) {
    if (a.size() != b.size()) {
        errors::throw_size_mismatch("vx::transform", a.size(), b.size());
    }
    std::vector<double> out(a.size());
    map<Abi>(std::span<double>(out), fn, a, b);
    return out;
}

VX_TARGET_END
