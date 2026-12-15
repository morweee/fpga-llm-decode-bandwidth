#!/usr/bin/env python3
"""
Compare every measured point with the model.

Reads the per-point CSVs written by scripts/run_point.sh (data/board/**/results.csv) and prints, for
each point: the five-run median and spread, achieved bandwidth, the model prediction, the
error against it, and flags.  Optionally writes a markdown table and a chart.

Model:
    latency = bytes / min(PORT_EFF * port_capacity, B_DRAM)
    port_capacity = nports * port_bytes * clock        PORT_EFF = 0.994 (burst overhead)
B_DRAM defaults to the wall we measured (2.33 GB/s); the datasheet peak (4.264 GB/s) is shown
next to it.  Change it with --bdram.

Flags:
    OFF-MODEL  |measured - model| / model > 20%  (the point gets its own experiment)
    SPREAD     (max - min) / median of the five runs > 5%  (not reproducible enough)
    FEWRUNS    fewer than all runs passed the correctness check
    DATE       timestamp before 2026 (the board has no battery clock; run_point.sh says to set
               the date first), so the row's time is wrong but its numbers are fine

Usage
    python3 sw/analyze.py                      # every data/board/**/results.csv (rows seen twice are kept once)
    python3 sw/analyze.py data/board/2026-12-01/results.csv --md out.md --plot out.png
    python3 sw/analyze.py --bdram 3.0e9        # what-if for the DRAM ceiling
Standard library only; the chart needs matplotlib (skipped with a note if missing).
"""
import argparse, csv, glob, os, sys

DRAM_PEAK = 4.264e9          # LPDDR4 x32 @ 1066 Mbps/pin
PORT_EFF = 0.994             # fraction of the port rate a burst stream reaches (64-beat bursts)
WALL_DEFAULT = 2.33e9        # measured ceiling, int8 on one 128-bit port (docs/results.md)
OFF_MODEL = 0.20
SPREAD_MAX = 0.05
# bytes per inference at n = 4096, for the model curves
BYTES = {"fp32": 4096 * 16384, "int16": 4096 * 8192, "int8": 4096 * 4096, "int4": 4096 * 2080}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_points(paths):
    pts, seen = [], set()
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                # The board appends to one CSV per SD card, so a later folder can repeat earlier rows.
                key = (r.get("label"), r.get("timestamp"))
                if key in seen:
                    continue
                seen.add(key)
                try:
                    pts.append(dict(
                        src=os.path.relpath(path, ROOT), ts=r["timestamp"], label=r["label"], prec=r["prec"],
                        np=int(r["nports"]), pb=int(r["port_bytes"]), clk=float(r["clock_mhz"]),
                        runs=int(r["runs"]), passed=int(r["passed"]),
                        med=float(r["median_ms"]), mn=float(r["min_ms"]), mx=float(r["max_ms"]),
                        bytes=float(r["bytes_per_inf"]), bw=float(r["bw_Bps_median"]),
                        arm=float(r["arm_ms_median"]) if r.get("arm_ms_median") not in (None, "", "NA") else None))
                except (KeyError, ValueError) as e:
                    print(f"skipping a row in {path}: {e}", file=sys.stderr)
    return pts


def model_ms(bytes_, cap, bdram):
    return 1e3 * bytes_ / min(PORT_EFF * cap, bdram)


def analyze(pts, bdram):
    rows = []
    for p in pts:
        cap = p["np"] * p["pb"] * p["clk"] * 1e6
        m_wall = model_ms(p["bytes"], cap, bdram)
        m_peak = model_ms(p["bytes"], cap, DRAM_PEAK)
        err = (p["med"] - m_wall) / m_wall
        spread = (p["mx"] - p["mn"]) / p["med"]
        flags = []
        if abs(err) > OFF_MODEL: flags.append("OFF-MODEL")
        if spread > SPREAD_MAX: flags.append("SPREAD")
        if p["passed"] < p["runs"]: flags.append("FEWRUNS")
        if p["ts"][:4].isdigit() and int(p["ts"][:4]) < 2026: flags.append("DATE")
        rows.append(dict(p, cap=cap, m_wall=m_wall, m_peak=m_peak, err=err, spread=spread, flags=flags,
                         vs_arm=(p["arm"] / p["med"]) if p["arm"] else None))
    return rows


HEAD = ["label", "prec", "ports x bytes @MHz", "capacity GB/s", "runs ok", "median ms", "spread %", "GB/s",
        "% of peak", "% of wall", "model ms (wall)", "model ms (peak)", "vs model %", "vs ARM", "flags"]


def table(rows, bdram):
    out = []
    for r in rows:
        out.append([r["label"], r["prec"], f'{r["np"]} x {r["pb"]*8}b @{r["clk"]:g}', f'{r["cap"]/1e9:.2f}',
                    f'{r["passed"]}/{r["runs"]}', f'{r["med"]:.3f}', f'{100*r["spread"]:.3f}', f'{r["bw"]/1e9:.3f}',
                    f'{100*r["bw"]/DRAM_PEAK:.1f}', f'{100*r["bw"]/bdram:.1f}', f'{r["m_wall"]:.3f}', f'{r["m_peak"]:.3f}',
                    f'{100*r["err"]:+.1f}', (f'{r["vs_arm"]:.2f}x' if r["vs_arm"] else "NA"), " ".join(r["flags"]) or "-"])
    return out


def to_markdown(rows, bdram):
    t = table(rows, bdram)
    w = ["| " + " | ".join(HEAD) + " |", "|" + "|".join("---" for _ in HEAD) + "|"]
    w += ["| " + " | ".join(r) + " |" for r in t]
    return "\n".join(w)


def to_text(rows, bdram):
    t = [HEAD] + table(rows, bdram)
    wd = [max(len(r[i]) for r in t) for i in range(len(HEAD))]
    return "\n".join("  ".join(c.ljust(wd[i]) for i, c in enumerate(r)) for r in t)


def plot(rows, bdram, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib or numpy missing: chart skipped", file=sys.stderr)
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")
    caps = np.logspace(np.log10(0.4e9), np.log10(1.2e10), 200)
    cols = {"fp32": "#444444", "int16": "#7a5195", "int8": "#c8102e", "int4": "#1f77b4"}
    for prec, by in BYTES.items():
        a.plot(caps / 1e9, [model_ms(by, c, bdram) for c in caps], color=cols[prec], lw=1.6, label=f"model {prec}")
        a.plot(caps / 1e9, [model_ms(by, c, DRAM_PEAK) for c in caps], color=cols[prec], lw=0.8, ls=":")
    for r in rows:
        a.errorbar(r["cap"] / 1e9, r["med"], yerr=[[r["med"] - r["mn"]], [r["mx"] - r["med"]]], fmt="o", ms=7,
                   color=cols.get(r["prec"], "k"), mec="k", capsize=3, zorder=5)
    a.axvline(bdram / 1e9, color="gray", ls="--", lw=1)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("interface capacity = ports x bytes x clock (GB/s)"); a.set_ylabel("latency per inference (ms)")
    a.set_title(f"Model (solid: B_DRAM {bdram/1e9:.2f} GB/s, dotted: datasheet peak) and measured points")
    a.title.set_fontsize(9); a.legend(fontsize=8); a.grid(alpha=0.25, which="both")
    names = [f'{r["label"]}' for r in rows]
    gb = [r["bw"] / 1e9 for r in rows]
    b.barh(range(len(rows)), gb, color=[cols.get(r["prec"], "k") for r in rows])
    b.axvline(DRAM_PEAK / 1e9, color="gray", ls=":", label="datasheet peak 4.26")
    b.axvline(bdram / 1e9, color="gray", ls="--", label=f"B_DRAM {bdram/1e9:.2f}")
    b.set_yticks(range(len(rows))); b.set_yticklabels(names, fontsize=8)
    for i, g in enumerate(gb):
        b.text(g, i, f" {g:.2f}", va="center", fontsize=8)
    b.set_xlabel("achieved bandwidth (GB/s)"); b.set_xlim(0, 4.8); b.legend(fontsize=8, loc="lower right")
    b.set_title("Achieved bandwidth per measured point"); b.title.set_fontsize(9)
    fig.savefig(path, dpi=150)
    print(f"chart written to {path}")


def concurrent_report(paths):
    for path in paths:
        with open(path, newline="") as f:
            rs = list(csv.DictReader(f))
        if not rs:
            continue
        print(f"\nCompeting traffic, {os.path.relpath(path, ROOT)} :")
        print(f'{"label":22s} {"run":>3s} {"thr":>3s} {"kernel GB/s":>12s} {"ARM GB/s":>10s} {"sum GB/s":>9s} '
              f'{"kernel alone":>13s} {"ARM alone":>10s} {"kernel kept %":>14s}')
        for r in rs:
            try:
                k, a_, s, ka, aa = (float(r[x]) / 1e9 for x in ("kernel_Bps", "arm_Bps", "sum_Bps", "kernel_alone_Bps", "arm_alone_Bps"))
            except (KeyError, ValueError):
                continue
            print(f'{r["label"]:22s} {r["run"]:>3s} {r["arm_threads"]:>3s} {k:12.3f} {a_:10.3f} {s:9.3f} {ka:13.3f} {aa:10.3f} {100*k/ka:14.1f}')
        print("Reading: a sum near the alone numbers' maximum means one shared DRAM ceiling; a sum well above it means per-client limits.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*", help="results.csv files (default: data/board/**/results.csv)")
    ap.add_argument("--bdram", type=float, default=WALL_DEFAULT, help="DRAM ceiling for the model, B/s")
    ap.add_argument("--md", help="write the table as markdown to this file")
    ap.add_argument("--plot", help="write the chart (PNG) to this file")
    args = ap.parse_args()

    paths = args.csv or sorted(p for p in glob.glob(os.path.join(ROOT, "data", "board", "**", "results.csv"), recursive=True))
    if not paths:
        print("no results.csv found under data/board/", file=sys.stderr); return 1
    pts = load_points(paths)
    if not pts:
        print("no usable rows", file=sys.stderr); return 1
    rows = analyze(pts, args.bdram)
    print(f"{len(rows)} points from {len(paths)} file(s); B_DRAM {args.bdram/1e9:.3f} GB/s, datasheet {DRAM_PEAK/1e9:.3f} GB/s\n")
    print(to_text(rows, args.bdram))
    flagged = [r for r in rows if r["flags"] and r["flags"] != ["DATE"]]
    print(f"\n{len(flagged)} point(s) with a flag other than DATE (each needs an experiment or an explanation)")
    if args.md:
        with open(args.md, "w") as f:
            f.write(to_markdown(rows, args.bdram) + "\n")
        print(f"markdown table written to {args.md}")
    if args.plot:
        plot(rows, args.bdram, args.plot)
    concurrent_report(sorted(glob.glob(os.path.join(ROOT, "data", "board", "**", "results_concurrent.csv"), recursive=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
