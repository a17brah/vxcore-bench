# vxcore-bench

Speed and accuracy of vxcore's vectorized math functions (`exp`, `log`, `sin`, `pow`,
`erf`, `normal_cdf`, `normal_inv`, ... in double precision) against Intel SVML, glibc's libmvec and SLEEF, at AVX2
(4 lanes) and AVX-512 (8 lanes), on the machines GitHub Actions hands out.

- `variants/<name>/` holds a snapshot of vxcore's headers. Several variants can be timed in the same job.
- `bench/compare.cpp` times each function over interleaved rounds, in rotating order. It reports ns per element,
  the max ULP error over the benchmark range, and the paired margin of vxcore over the faster of SVML's default tier and
  libmvec, as a median with its 10th and 90th percentiles.
- `bench/implied_vol.cpp` times vxcore's implied Black volatility (one option, one batch, and the span kernels
  of a variant that carries `src/`) on two datasets, ns per option; it writes `<variant>.ivol.txt`. Run only those
  variants with the workflow's `variants` input.
- `bench/op_costs.cpp` measures the latency and throughput of single instructions; `bench/gather_cost.cpp` measures
  the cost of a hardware gather.

Run: Actions -> bench -> Run workflow (number of jobs, rounds, functions). Collect:

```bash
gh run download <run id> -D dl && python3 tools/collect.py dl results.csv
```

## Licenses

- vxcore and this repository: MIT (`LICENSE`).
- `third_party/sleef/`: inline headers generated from SLEEF, Boost Software License 1.0 (`third_party/sleef/LICENSE.txt`).
- Intel SVML is not part of this repository. `ci/get_svml.sh` downloads Intel's runtime (`intel-cmplr-lib-rt`) from
  PyPI at run time, under Intel's own license.
