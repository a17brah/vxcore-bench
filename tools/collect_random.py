#!/usr/bin/env python3
"""Tables of the random benchmark, per CPU model, from downloaded results.

Usage: python3 tools/collect_random.py <results dir>
ns per draw: the median over the jobs on that CPU of the best of a job's rounds, for rows of 256 and of 1024 values.
"""
import collections
import os
import statistics
import sys

from collect import cpu_info


def main():
    data, version = {}, set()
    for dirpath, _, files in os.walk(sys.argv[1]):
        if "cpu.txt" not in files:
            continue
        cpu = cpu_info(os.path.join(dirpath, "cpu.txt"))[0]
        for f in files:
            if not f.endswith(".random.txt"):
                continue
            width, job = "", {}
            for line in open(os.path.join(dirpath, f), errors="replace"):
                if line.startswith("== "):
                    width = line[3:].strip()
                elif "oneAPI Math Kernel Library" in line or "oneMKL" in line:
                    version.add(line.strip())
                elif line[:8].strip() in ("vxcore", "onemkl", "std") and len(line) > 60:
                    key = (width, line[:8].strip() + " " + line[9:43].strip())
                    values = [float(x) for x in line[43:].split()]
                    old = job.get(key, values)
                    job[key] = [min(a, b) for a, b in zip(old, values)]
                elif line.startswith("onemkl") or "rror" in line:
                    print(f"{dirpath}: {line.strip()}", file=sys.stderr)
            for key, values in job.items():
                data.setdefault(cpu, collections.OrderedDict()).setdefault(key, []).append(values)
    print("\n".join(sorted(version)))
    for cpu, rows in sorted(data.items()):
        for width in ("AVX2", "AVX-512"):
            mine = [(k[1], v) for k, v in rows.items() if k[0] == width]
            if not mine:
                continue
            print(f"\n## {cpu}, {width} ({len(mine[0][1])} jobs)")
            print(f"{'':44s}{'256':>8s}{'1024':>8s}")
            for name, v in mine:
                print(f"{name:44s}" + "".join(f"{statistics.median(c):8.3f}" for c in zip(*v)))


if __name__ == "__main__":
    main()
