#!/bin/bash
# Builds the benchmarks for every variant under variants/ (or the ones named) into out/<variant>/. A variant's BENCHES
# file lists the ones it takes part in: math, ivol, interp, parallel, random.
# Needs g++-14; for math, Intel's runtime (libsvml.so ...) in $SVML_LIB (ci/get_svml.sh fetches it from PyPI); for
# random, oneMKL in $MKL_DIR (ci/get_mkl.sh, the same way); for interp and parallel, the packages of ci/get_libs.sh.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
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
    has() { grep -qw "$1" "$d/BENCHES"; }
    mkdir -p "$o"
    for w in 4 8; do
        m=$([ $w = 4 ] && echo x86-64-v3 || echo x86-64-v4)
        vx="g++-14 -std=c++23 -O3 -march=$m -ffp-contract=off -DNDEBUG $extra -I$d/include"
        spans="$d/src/array.cpp $d/src/target.cpp $d/src/error.cpp" # the span kernels, built for this width
        if has math; then # the math functions against SVML, libmvec and SLEEF
            L=${SVML_LIB:?set SVML_LIB to the directory holding libsvml.so}
            g++-14 -std=c++23 -O2 -march=$m -ffp-contract=off $extra -DW=$w -I"$d/include" -I"$d/testhdr" -I"$SI" \
                "$root/bench/compare.cpp" -o "$o/bench_w$w" -L"$L" -Wl,-rpath,"$L" -lsvml -lirc -lintlc -lmvec -lm
        fi
        if has ivol; then # implied volatility
            $vx "$root/bench/implied_vol.cpp" $spans -o "$o/ivol_w$w" -lm
        fi
        if has interp; then # interpolation against QuantLib, whose templates are compiled as a user's AVX2 build would
            g++-14 -std=c++23 -O3 -march=x86-64-v3 -DNDEBUG -c "$root/bench/interp/ql_side.cpp" -o "$o/ql_side.o"
            $vx "$root/bench/interp/compare.cpp" $spans "$o/ql_side.o" -o "$o/interp_w$w" -lQuantLib -lm
        fi
        if has random; then # random draws against oneMKL
            M=${MKL_DIR:?set MKL_DIR to the directory ci/get_mkl.sh made}
            $vx -DVXR_MKL -I"$M/include" "$root/bench/random.cpp" "$d"/src/random*.cpp "$d/src/target.cpp" \
                "$d/src/error.cpp" -o "$o/random_w$w" -L"$M/lib" -Wl,-rpath,"$M/lib" -lmkl_rt -lm
        fi
    done
    if has parallel; then # parallel loops: one program per runtime
        p=$o/parallel
        mkdir -p "$p"
        base="g++-14 -std=c++23 -O3 -DNDEBUG -pthread"
        for s in parallel error; do $base -march=x86-64 -I"$d/include" -c "$d/src/$s.cpp" -o "$o/$s.o"; done
        $base -march=x86-64-v3 -I"$d/include" "$root/bench/parallel.cpp" "$o/parallel.o" "$o/error.o" -o "$p/1_vxcore"
        $base -march=x86-64-v3 -w "$root/bench/parallel.cpp" -DVXP_TBB -o "$p/2_tbb" -ltbb
        $base -march=x86-64-v3 -w "$root/bench/parallel.cpp" -DVXP_OMP -fopenmp -o "$p/3_openmp"
        $base -march=x86-64-v3 -w "$root/bench/parallel.cpp" -DVXP_KOKKOS -fopenmp -o "$p/4_kokkos" -lkokkoscore
    fi
    echo "built $v"
done
