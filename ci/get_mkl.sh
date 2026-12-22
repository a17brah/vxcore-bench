#!/bin/bash
# Downloads oneMKL from PyPI (the wheels `mkl` and `mkl-include` and what they depend on) and prints the directory that
# holds its include/ and lib/. Only when a variant to be built asks for it (BENCHES: random). It is fetched at run time,
# not stored in this repository: it is under Intel's license, not this repository's.
# Usage: bash ci/get_mkl.sh [variant ...]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
ver=${MKL_VERSION:-2026.3.0}
dir=${MKL_HOME:-$HOME/mkl}
need=
for v in ${*:-$(ls "$root/variants")}; do
    grep -qw random "$root/variants/$v/BENCHES" && need=1
done
[ -n "$need" ] || exit 0
if [ ! -e "$dir/lib/libmkl_rt.so" ]; then
    rm -rf "$dir"; mkdir -p "$dir/whl" "$dir/x" "$dir/lib" "$dir/include"
    python3 -m pip download --quiet "mkl==$ver" "mkl-include==$ver" -d "$dir/whl" >&2
    for w in "$dir"/whl/*.whl; do python3 -m zipfile -e "$w" "$dir/x/$(basename "$w" .whl)"; done
    find "$dir/x" -path '*/data/lib/*.so*' -exec ln -sf -t "$dir/lib" {} +
    find "$dir/x" -path '*/data/include/*.h' -exec ln -sf -t "$dir/include" {} +
    [ -e "$dir/lib/libmkl_rt.so" ] || ln -s "$(ls "$dir"/lib/libmkl_rt.so.* | head -1)" "$dir/lib/libmkl_rt.so"
fi
echo "$dir"
