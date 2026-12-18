#!/bin/bash
# Downloads Intel's compiler runtime (which holds libsvml.so) from PyPI and prints the directory of the libraries.
# It is fetched at run time, not stored in this repository: it is under Intel's license, not this repository's.
set -euo pipefail
ver=${SVML_VERSION:-2026.3.0}
dir=${1:-$HOME/svml}
if [ ! -f "$dir/lib/libsvml.so" ]; then
    rm -rf "$dir"; mkdir -p "$dir/whl"
    python3 -m pip download --quiet --no-deps \
        "intel-cmplr-lib-rt==$ver" -d "$dir/whl" >&2
    (cd "$dir/whl" && python3 -m zipfile -e ./*.whl x)
    ln -s "$(ls -d "$dir"/whl/x/*/data/lib | head -1)" "$dir/lib"
fi
echo "$dir/lib"
