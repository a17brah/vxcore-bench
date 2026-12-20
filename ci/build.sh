#!/bin/bash
# Builds the benchmarks for every variant under variants/ (or the ones named) into out/<variant>/.
# Needs g++-14 and Intel's runtime (libsvml.so ...) in $SVML_LIB (ci/get_svml.sh fetches it from PyPI).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
L=${SVML_LIB:?set SVML_LIB to the directory holding libsvml.so}
SI=$root/third_party/sleef
variants=${*:-$(ls "$root/variants")}
mkdir -p "$root/out/common"
g++-14 -O2 -std=c++20 -static -march=x86-64-v3 "$root/bench/gather_cost.cpp" -o "$root/out/common/gather_avx2"
g++-14 -O2 -std=c++20 -static -march=x86-64-v4 "$root/bench/gather_cost.cpp" -o "$root/out/common/gather_avx512"
g++-14 -O2 -std=c++20 -static -march=x86-64-v3 -DW=4 "$root/bench/op_costs.cpp" -o "$root/out/common/op_costs_w4"
g++-14 -O2 -std=c++20 -static -march=x86-64-v4 -DW=8 "$root/bench/op_costs.cpp" -o "$root/out/common/op_costs_w8"
for v in $variants; do
    d=$root/variants/$v
    o=$root/out/$v
    extra=$(cat "$d/CXXFLAGS" 2>/dev/null || true)   # optional per-variant compile flags
    mkdir -p "$o"
    for w in 4 8; do
        m=$([ $w = 4 ] && echo x86-64-v3 || echo x86-64-v4)
        if [ -d "$d/testhdr" ]; then # the math functions against SVML, libmvec and SLEEF
            g++-14 -std=c++23 -O2 -march=$m -ffp-contract=off $extra -DW=$w -I"$d/include" -I"$d/testhdr" -I"$SI" \
                "$root/bench/compare.cpp" -o "$o/bench_w$w" -L"$L" -Wl,-rpath,"$L" -lsvml -lirc -lintlc -lmvec -lm
        fi
        if [ -d "$d/src" ]; then # implied volatility, with the span kernels of src/ built for this width
            g++-14 -std=c++23 -O3 -march=$m -ffp-contract=off -DNDEBUG $extra -I"$d/include" \
                "$root/bench/implied_vol.cpp" "$d/src/array.cpp" "$d/src/target.cpp" "$d/src/error.cpp" \
                -o "$o/ivol_w$w" -lm
        fi
    done
    echo "built $v"
done
