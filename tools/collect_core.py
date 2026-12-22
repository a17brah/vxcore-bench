#!/usr/bin/env python3
"""Tables of the interpolation and parallel benchmarks, per CPU model, from downloaded results.

Usage: python3 tools/collect_core.py <results dir>
Every number is the median over the jobs on that CPU of the median over a job's rounds. `n` is the number of jobs.
"""
import collections
import os
import re
import statistics
import sys

from collect import cpu_info


def parallel_rows(path):
    """(threads, runtime) -> list of rounds, each a list of ns; and the names of the columns."""
    rows, names, threads = collections.OrderedDict(), [], None
    for line in open(path, errors="replace"):
        m = re.match(r"(\d+) threads", line)
        if m:
            threads = int(m[1])
            continue
        fields = line[16:].replace("|", " ").split()
        if fields and fields[0] == "empty":
            names = fields
        elif threads and names and len(fields) == len(names):
            rows.setdefault((threads, line[:16].strip()), []).append([float(f) for f in fields])
    return rows, names


def interp_rows(path):
    """(width, knots, n, curve) -> [QuantLib, vx double, vx span, vx uniform]; (width, "fit", rule) -> {n: ratio}."""
    query, fit, width = collections.OrderedDict(), collections.OrderedDict(), ""
    for line in open(path, errors="replace"):
        if line.startswith("== AVX"):
            width = "avx2" if line.startswith("== AVX2") else "avx512"
        f = line.split()
        if not f or not f[-1].endswith("x"): # a header, or a rule QuantLib does not have
            continue
        if len(f) == 11 and re.match(r"(unif|pill)\d+$", f[0]):
            query[(width, f[0], f[2])] = [float(x) if x != "-" else float("nan") for x in f[6:10]]
        elif len(f) >= 10 and re.match(r"(unif|pill)\d+$", f[0]):
            rule = " ".join(f[2:-7])
            fit[(width, f[0], rule)] = [float(f[-3]), float(f[-2])]
    return query, fit


def medians(lists):
    return [statistics.median(c) for c in zip(*lists)]


def main():
    par, itp, fits, names = {}, {}, {}, []
    for dirpath, _, files in os.walk(sys.argv[1]):
        if "cpu.txt" not in files:
            continue
        cpu, _, _ = cpu_info(os.path.join(dirpath, "cpu.txt"))
        for f in sorted(files):
            path = os.path.join(dirpath, f)
            if f.endswith(".parallel.txt"):
                rows, names = parallel_rows(path)
                for key, rounds in rows.items():
                    par.setdefault(cpu, collections.OrderedDict()).setdefault(key, []).append(medians(rounds))
            elif f.endswith(".interp.txt"):
                query, fit = interp_rows(path)
                for key, v in query.items():
                    itp.setdefault(cpu, collections.OrderedDict()).setdefault(key, []).append(v)
                for key, v in fit.items():
                    fits.setdefault(cpu, collections.OrderedDict()).setdefault(key, []).append(v)
    for cpu, rows in sorted(par.items()):
        print(f"\n## {cpu}: parallel, median ns per call")
        print(f"{'threads runtime':20s} {'n':>2s}" + "".join(f"{n:>9s}" for n in names))
        for (threads, name), jobs in sorted(rows.items(), key=lambda r: r[0][0]):
            print(f"{threads:2d} {name:17s} {len(jobs):2d}" + "".join(f"{v:9.0f}" for v in medians(jobs)))
    for cpu, rows in sorted(itp.items()):
        print(f"\n## {cpu}: interpolation, ns per query")
        print(f"{'width knots    curve':30s} {'n':>2s} {'QuantLib':>9s} {'vx dbl':>9s} {'vx span':>9s} {'vx unif':>9s}")
        for (width, knots, curve), jobs in rows.items():
            print(f"{width:7s}{knots:10s}{curve:13s} {len(jobs):2d}" + "".join(f"{v:10.2f}" for v in medians(jobs)))
    for cpu, rows in sorted(fits.items()):
        print(f"\n## {cpu}: cubic fits, ns per fit")
        print(f"{'width knots    rule':42s} {'n':>2s} {'vx':>10s} {'QuantLib':>10s} {'QL/vx':>6s}")
        for (width, knots, rule), jobs in rows.items():
            vx, ql = medians(jobs)
            print(f"{width:7s}{knots:10s}{rule:25s} {len(jobs):2d}{vx:10.0f}{ql:10.0f}{ql / vx:7.2f}")


if __name__ == "__main__":
    main()
