#pragma once

/// The target of this translation unit, read from its compile flags.
///
/// A target is an instruction set vxcore compiles for. Target-dependent code (everything under `vx/simd`, the math
/// kernels) lives in an inline namespace named after the target, so two translation units compiled for different
/// targets never share a symbol:
///
///     VX_TARGET_BEGIN            // namespace vx { inline namespace v3 {
///     ...
///     VX_TARGET_END              // } }
///
/// `scalar` needs nothing, `v3` is AVX2 with FMA, `v4` is AVX-512 with F, DQ, VL, BW and CD.

#if !defined(__x86_64__)
#error "vxcore supports x86-64 only"
#endif
#if !defined(__GNUC__)
#error "vxcore supports GCC and Clang only"
#endif

#define VX_TARGET_ID_SCALAR 0
#define VX_TARGET_ID_V3 1
#define VX_TARGET_ID_V4 2

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__AVX512BW__) &&                 \
        defined(__AVX512CD__) && defined(__AVX2__) && defined(__FMA__)
#define VX_TARGET_ID VX_TARGET_ID_V4
#define VX_TARGET_NS v4
#elif defined(__AVX2__) && defined(__FMA__)
#define VX_TARGET_ID VX_TARGET_ID_V3
#define VX_TARGET_NS v3
#else
#define VX_TARGET_ID VX_TARGET_ID_SCALAR
#define VX_TARGET_NS scalar
#endif

#define VX_HAS_AVX2 (VX_TARGET_ID >= VX_TARGET_ID_V3)
#define VX_HAS_AVX512 (VX_TARGET_ID >= VX_TARGET_ID_V4)

// A vector type as a template argument loses its alignment attribute in the argument (it keeps it in the object), and
// GCC says so on every instantiation; passing a 512-bit value in a build without AVX-512 would change the calling
// convention, and GCC says that too. Neither applies to code that is compiled once per target.
#define VX_TARGET_BEGIN                                                                                                \
    _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wignored-attributes\"")                          \
            _Pragma("GCC diagnostic ignored \"-Wpsabi\"") namespace vx {                                               \
        inline namespace VX_TARGET_NS {
#define VX_TARGET_END                                                                                                  \
    }                                                                                                                  \
    }                                                                                                                  \
    _Pragma("GCC diagnostic pop")

/// Inlined into its caller at every optimisation level. The intrinsic wrappers carry it so that a debug build does not
/// pay a call per vector operation.
#define VX_INLINE [[gnu::always_inline]] inline

#define VX_CAT_(a, b) a##b
#define VX_CAT(a, b) VX_CAT_(a, b)
#define VX_STR_(a) #a
#define VX_STR(a) VX_STR_(a)
