# vxcore-bench

Speed and accuracy of vxcore's vectorized math functions (`exp`, `log`, `sin`, `pow`,
`erf`, `normal_cdf`, `normal_inv`, ... in double precision) against Intel SVML, glibc's libmvec and SLEEF, at AVX2
(4 lanes) and AVX-512 (8 lanes), on the machines GitHub Actions hands out.

- `variants/<name>/` holds a snapshot of vxcore's headers. Several variants can be timed in the same job.
- `bench/compare.cpp` times each function over interleaved rounds, in rotating order. It reports ns per element,
  the max ULP error over the benchmark range, and the paired margin of vxcore over the faster of SVML's default tier and
  libmvec, as a median with its 10th and 90th percentiles.
- `bench/implied_vol.cpp` times vxcore's implied Black volatility (one option, one batch, and the span kernels
  of a variant that carries `src/`) on two datasets, ns per option; it writes `<variant>.ivol.txt`.
- `bench/interp/` compares vxcore's interpolation with QuantLib's: differences, ns per query and per fit
  (`<variant>.interp.txt`).
- `bench/parallel.cpp` times vxcore's parallel loops, reductions and nested loops next to oneTBB, OpenMP (libgomp) and
  Kokkos: the median ns per call, on as many threads as cores and as CPUs (`<variant>.parallel.txt`). Both are copies of
  vxcore's `tools/interp_compare` and `tools/parallel_compare`, which describe the cases.
- `bench/random.cpp` times vxcore's random draws (bits, uniforms, normals) next to oneMKL's vector statistics, on one core,
  for rows of 256 and of 1024 values (`<variant>.random.txt`); a copy of vxcore's `tools/random_compare`. `ci/get_mkl.sh`
  downloads oneMKL from PyPI at run time; it is not in this repository.
- A variant's `BENCHES` file lists the benchmarks it takes part in (`math`, `ivol`, `interp`, `parallel`, `random`); the
  workflow's `variants` input chooses the variants to run.
- `bench/op_costs.cpp` measures the latency and throughput of single instructions; `bench/gather_cost.cpp` measures
  the cost of a hardware gather.

Run: Actions -> bench -> Run workflow (number of jobs, rounds, functions). Collect:

```bash
gh run download <run id> -D dl && python3 tools/collect.py dl results.csv    # the math functions
python3 tools/collect_core.py dl                                              # interpolation and parallel loops
python3 tools/collect_random.py dl                                            # random draws
```

## Licenses

- vxcore and this repository: MIT (`LICENSE`).
- `third_party/sleef/`: inline headers generated from SLEEF, Boost Software License 1.0 (`third_party/sleef/LICENSE.txt`).
- QuantLib, Boost, oneTBB and Kokkos are not part of this repository: `ci/get_libs.sh` installs Ubuntu's packages.
- Intel SVML is not part of this repository. `ci/get_svml.sh` downloads Intel's runtime (`intel-cmplr-lib-rt`) from
  PyPI at run time, under Intel's own license.
