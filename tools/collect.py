#!/usr/bin/env python3
"""Turns downloaded results (results/<run>-<job>/{cpu,<variant>}.txt, from `gh run download`) into one CSV.

Usage: python3 tools/collect.py <results dir> [out.csv]
One row per run, job, variant, width and function: the CPU model, ns per element of vxcore and of each rival, the max
ULP of each, and the paired margin of vxcore over the faster of SVML and libmvec (median, p10, p90, in percent).
"""
import csv
import os
import re
import sys

ROW = re.compile(
    r"^(\w+)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+\|"
    r"\s+([\d.]+|nan)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+([\d.]+|nan)\s+\|"
    r"\s+([+-]?\d+)%\s+\[\s*([+-]?\d+),\s*([+-]?\d+)\]")
COLS = ["vx", "svml", "svml_ha", "libmvec", "sleef"]


def cpu_info(path):
    model, fam_model, avx512 = "", "", ""
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if line.startswith("Model name:"):
                model = line.split(":", 1)[1].strip()
            elif line.startswith("== model"):
                fam_model = line[len("== model"):].strip()
            elif line.startswith("== avx512"):
                avx512 = "yes" if "avx512f" in line else "no"
    return model, fam_model, avx512


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "results.csv"
    rows = []
    for dirpath, _, files in os.walk(src):
        if "cpu.txt" not in files:
            continue
        tag = os.path.basename(dirpath)
        run, _, job = tag.rpartition("-")
        model, fam_model, avx512 = cpu_info(os.path.join(dirpath, "cpu.txt"))
        for f in sorted(files):
            if f in ("cpu.txt", "op_costs.txt") or not f.endswith(".txt"):
                continue
            variant, width = f[:-4], ""
            for line in open(os.path.join(dirpath, f), errors="replace"):
                if line.startswith("== AVX2"):
                    width = "avx2"
                elif line.startswith("== AVX-512"):
                    width = "avx512"
                m = ROW.match(line)
                if m and width:
                    g = m.groups()
                    r = {"run": run, "job": job, "cpu": model, "model_microcode": fam_model, "has_avx512": avx512,
                         "variant": variant, "width": width, "fn": g[0]}
                    for i, c in enumerate(COLS):
                        r[c + "_ns"] = g[1 + i]
                        r[c + "_ulp"] = g[6 + i]
                    r["margin"], r["p10"], r["p90"] = g[11], g[12], g[13]
                    rows.append(r)
    if not rows:
        sys.exit("no result rows found under " + src)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
