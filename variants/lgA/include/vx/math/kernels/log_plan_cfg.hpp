// Variant lgA (round 1). Included inside batch_ops.hpp, after LogPlan.
//   AVX2 / scalar logarithm tables: set g128, read by 'gather' (regs = lookup8/16 permutes, gather = vgatherqpd x2, pair = 16-byte loads of {invc, logc})
//   AVX-512 logarithm tables of log1p / asinh / acosh / atanh: set p16, read by 'regs'
//   AVX-512 log, log2, log10 by vgetmantpd / vgetexppd (log_gm): 1
//   AVX-512 normal_inv / erfinv rows: mode 2 (0 = 16-byte loads as before, 1 = 12 gathers, 2 = 32 rows by vpermt2pd + blend, 3 = 16 rows of degree 15 by vpermt2pd)
template<> struct log_plan_of<abi::Scalar> { using type = LogPlan<poly::log_tab::g128, LogLoad::gather>; };
template<> struct log_plan_of<abi::Avx2> { using type = LogPlan<poly::log_tab::g128, LogLoad::gather>; };
template<> struct log_plan_of<abi::Avx512> { using type = LogPlan<poly::log_tab::p16, LogLoad::regs>; };
#define VX_NINV512_MODE 2
#define VX_LOG512_GM 1
