#!/bin/bash
# Runs the built benchmarks on this machine and writes results/<tag>/: cpu.txt, op_costs.txt, <variant>.txt (the math
# functions), <variant>.ivol.txt (implied volatility; IVOL_N options, IVOL_REPS passes), <variant>.interp.txt
# (interpolation) and <variant>.parallel.txt (parallel loops, on as many threads as cores and as CPUs, PARALLEL_ROUNDS
# times in turn, not pinned) and <variant>.random.txt (random draws, RANDOM_ROUNDS times).
# The variants run in turn, each at AVX2 and, when the CPU has it, AVX-512; XBENCH_ROUNDS sets the rounds.
# Usage: bash ci/run.sh <tag> [function ...]
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tag=$1; shift
r=$root/results/$tag
mkdir -p "$r"
has512() { grep -q avx512f /proc/cpuinfo && grep -q avx512dq /proc/cpuinfo && grep -q avx512vl /proc/cpuinfo && grep -q avx512bw /proc/cpuinfo; }
pin() { if command -v taskset >/dev/null; then taskset -c "$(( $(nproc) - 1 ))" "$@"; else "$@"; fi; }
{
    lscpu
    echo "== model $(grep -m1 -E '^model\s' /proc/cpuinfo | grep -oE '[0-9]+$') microcode $(grep -m1 microcode /proc/cpuinfo | grep -oE '0x[0-9a-f]+')"
    echo "== avx512 $(grep -o 'avx512[a-z0-9_]*' /proc/cpuinfo | sort -u | tr '\n' ' ')"
    echo "== glibc $(ldd --version | head -1 | grep -oE '[0-9.]+$')"
    echo "== gather"; "$root/out/common/gather_avx2"; has512 && "$root/out/common/gather_avx512"
} > "$r/cpu.txt" 2>&1
{ pin "$root/out/common/op_costs_w4"; has512 && pin "$root/out/common/op_costs_w8"; } > "$r/op_costs.txt" 2>&1
for o in "$root"/out/*/; do
    v=$(basename "$o"); [ "$v" = common ] && continue
    if [ -x "$o/bench_w4" ]; then
        {
            echo "== AVX2"; pin "$o/bench_w4" "$@"
            if has512; then echo "== AVX-512"; pin "$o/bench_w8" "$@"; else echo "== AVX-512: none on this CPU"; fi
        } > "$r/$v.txt" 2>&1
    fi
    if [ -x "$o/ivol_w4" ]; then
        {
            echo "== AVX2"; pin "$o/ivol_w4" ${IVOL_N:-2000000} ${IVOL_REPS:-9}
            if has512; then echo "== AVX-512"; pin "$o/ivol_w8" ${IVOL_N:-2000000} ${IVOL_REPS:-9}
            else echo "== AVX-512: none on this CPU"; fi
        } > "$r/$v.ivol.txt" 2>&1
    fi
    if [ -x "$o/interp_w4" ]; then
        {
            echo "== AVX2"; pin "$o/interp_w4"
            if has512; then echo "== AVX-512"; pin "$o/interp_w8"; else echo "== AVX-512: none on this CPU"; fi
        } > "$r/$v.interp.txt" 2>&1
    fi
    if [ -x "$o/random_w4" ]; then # RANDOM_ROUNDS times; oneMKL on one thread, and held to AVX2 beside vxcore's AVX2
        for _ in $(seq "${RANDOM_ROUNDS:-3}"); do
            echo "== AVX2"; MKL_THREADING_LAYER=SEQUENTIAL MKL_ENABLE_INSTRUCTIONS=AVX2 pin "$o/random_w4"
            if has512; then echo "== AVX-512"; MKL_THREADING_LAYER=SEQUENTIAL pin "$o/random_w8"; fi
        done > "$r/$v.random.txt" 2>&1
    fi
    if [ -d "$o/parallel" ]; then
        cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
        echo "== cores $cores cpus $(nproc)" > "$r/$v.parallel.txt"
        for _ in $(seq "${PARALLEL_ROUNDS:-3}"); do
            for t in $(printf '%s\n' "$cores" "$(nproc)" | sort -nu); do
                [ "$t" -gt 1 ] || continue
                for p in "$o"/parallel/*; do
                    "$p" "$t" $([ "$(basename "$p")" = 1_vxcore ] && echo header) >> "$r/$v.parallel.txt" 2> /dev/null \
                        || echo "$(basename "$p"): failed" >> "$r/$v.parallel.txt"
                done
            done
        done
    fi
done
grep -m1 "Model name" "$r/cpu.txt"
