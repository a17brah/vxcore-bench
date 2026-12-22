#!/bin/bash
# Installs the libraries the interpolation and parallel benchmarks compare with, from Ubuntu's packages: QuantLib (and
# Boost's headers), oneTBB and Kokkos. OpenMP comes with GCC. Only when a variant to be built asks for them.
# Usage: bash ci/get_libs.sh [variant ...]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
packages=
for v in ${*:-$(ls "$root/variants")}; do
    for b in $(cat "$root/variants/$v/BENCHES"); do
        case $b in
            interp) packages+=" libquantlib0-dev libboost-dev" ;;
            parallel) packages+=" libtbb-dev libkokkos-dev" ;;
        esac
    done
done
[ -z "$packages" ] || { sudo apt-get update -qq && sudo apt-get install -y -qq $packages > /dev/null; }
