#!/usr/bin/env python3
"""
One-panel overview chart of the study: latency per inference against what the memory port can
carry, for the four weight formats, with the measured points and the model.

    python3 sw/plot_overview.py [results.csv] [-o docs/figures/latency_vs_port.png]

Reads the 13 grid points from the board CSV (default data/board/2026-12-01/results.csv).
Model line per format: time = weight bytes / min(port capacity, memory limit).
Needs matplotlib.
"""
import argparse, csv, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MEM_LIMIT = 2.33      # GB/s, measured on int8 with one 128-bit port (docs/results.md)
PEAK = 4.264          # GB/s, LPDDR4 datasheet: 32 pins x 1066 Mbps
GRID = {"p32n1_b4_300", "p32n1_b8_300", "p32n1_b16_300", "p16n1_b4_300", "p16n1_b8_300",
        "p16n1_b16_300", "p8n1_b4_300", "p8n1_b8_300", "p8n1_hp0_300", "p8n2_hp02_300",
        "p4n1_b4_300", "p4n1_b8_300", "p4n1_b16_300"}

# Reference palette, light mode, categorical slots 1-4 in fixed order (validated with the
# dataviz validator: no failing check; the contrast warning is relieved by a direct label on
# every line).
SURFACE, TEXT, TEXT2, GRIDC = "#ffffff", "#191919", "#666666", "#e6e6e6"
FORMATS = [  # name, bytes per inference, series color
    ("fp32", 67_108_864, "#257de0"),
    ("int16", 33_554_432, "#f47230"),
    ("int8", 16_777_216, "#00b894"),
    ("int4", 8_519_680, "#f2a600"),
]
PORTS = [(1.2, "1 × 32-bit"), (2.4, "1 × 64-bit"), (4.8, "1 × 128-bit"), (9.6, "2 × 128-bit")]


def load(path):
    pts = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] in GRID:
                cap = int(r["nports"]) * int(r["port_bytes"]) * float(r["clock_mhz"]) / 1e3  # GB/s
                pts.append((r["prec"], cap, float(r["median_ms"])))
    return pts


def model_ms(nbytes, cap):
    return nbytes / (min(cap, MEM_LIMIT) * 1e9) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=os.path.join(ROOT, "data", "board", "2026-12-01", "results.csv"))
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "docs", "figures", "latency_vs_port.png"))
    args = ap.parse_args()
    pts = load(args.csv)
    if len(pts) != len(GRID):
        print(f"expected {len(GRID)} grid points, found {len(pts)}", file=sys.stderr)
        return 1

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11, "axes.edgecolor": GRIDC, "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    })
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    x0, x1 = 0.95, 12.5
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(x0, x1); ax.set_ylim(2.6, 85)

    # recessive hairline grid, solid
    yt = [3, 5, 10, 20, 50]
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.xaxis.set_major_locator(FixedLocator([c for c, _ in PORTS])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{name}\n{c:g} GB/s" for c, name in PORTS])
    ax.grid(True, color=GRIDC, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("what the kernel's memory port can carry at 300 MHz", labelpad=10)
    ax.set_ylabel("ms per inference (log scale)", labelpad=8)

    # reference lines: 1.5px dashed, secondary text color, name and number at the end
    for xv, label in ((MEM_LIMIT, f"measured memory limit\n{MEM_LIMIT:.2f} GB/s"),
                      (PEAK, f"LPDDR4 datasheet peak\n{PEAK:.2f} GB/s")):
        ax.axvline(xv, color=TEXT2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.text(xv * 1.025, 80, label, color=TEXT2, fontsize=9.5, va="top", ha="left")

    # regions
    ax.text(1.55, 2.85, "port is the limit:\nhalf the port width, twice the time", color=TEXT2,
            fontsize=9.5, ha="center", va="bottom")
    ax.text(PEAK * 1.06, 2.85, "memory is the limit:\na wider or second port changes nothing", color=TEXT2,
            fontsize=9.5, ha="left", va="bottom")

    # model lines (2px) and measured points (r >= 4, 2px surface ring)
    xs = [x0 * (x1 / x0) ** (i / 300) for i in range(301)]
    for name, nbytes, color in FORMATS:
        ax.plot(xs, [model_ms(nbytes, x) for x in xs], color=color, linewidth=2,
                solid_capstyle="round", solid_joinstyle="round", zorder=2)
        px = [(c, ms) for p, c, ms in pts if p == name]
        ax.scatter([c for c, _ in px], [ms for _, ms in px], s=64, color=color,
                   edgecolors=SURFACE, linewidths=2, zorder=3)
        # direct label at the right end, in text ink
        ax.text(x1 * 1.015, model_ms(nbytes, x1), f"{name}  {nbytes / 1e6:.1f} MB",
                color=TEXT, fontsize=10.5, va="center", ha="left", clip_on=False)

    # one selective annotation: the best point once accuracy counts
    best = next(ms for p, c, ms in pts if p == "int8" and abs(c - 2.4) < 0.01)
    ax.annotate(f"best usable point: int8, 64-bit port\n{best:.2f} ms, 2.8% output error",
                xy=(2.4, best), xytext=(5.0, 10.2), color=TEXT, fontsize=9.5,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=1, shrinkA=2, shrinkB=6))

    fig.text(0.065, 0.965, "A 4096 × 4096 LLM decode layer on a small FPGA is limited by its memory",
             fontsize=14.5, fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(0.065, 0.915,
             "Ultra96-V2 (Zynq UltraScale+ ZU3EG, LPDDR4). Dots: median of 5 board runs. "
             "Lines: weight bytes ÷ min(port, memory limit).",
             fontsize=10, color=TEXT2, ha="left", va="top")
    fig.subplots_adjust(left=0.085, right=0.83, top=0.84, bottom=0.15)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"{len(pts)} points, chart written to {os.path.relpath(args.out, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
