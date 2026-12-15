#!/usr/bin/env python3
"""
Index of every hardware build: one row per folder in data/builds/routed/, read from the
post-route reports Vivado wrote for that build.

    python3 sw/collect_builds.py            # writes data/builds/builds.csv and prints it

Columns
    tag            folder name: p<bits>n<ports>[_b<port bytes>][_<variant>]_<clock MHz>
    clock_mhz      kernel clock, from the clock the kernel's timing paths use
    wns_ns, whs_ns worst setup / hold slack on the kernel clock after routing
    wns_design_ns  worst setup slack of the whole design (platform and clock crossings
                   included); this is the number Vivado's pass or fail is based on
    timing_met     "yes" when the report says all user timing constraints are met
    lut, reg, bram, dsp   the krnl_fc row of the kernel utilization report (post-route)
    hls_dir        the matching C synthesis reports in data/builds/hls/

Standard library only.
"""
import csv, glob, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ROUTED = os.path.join(ROOT, "data", "builds", "routed")
HLS = os.path.join(ROOT, "data", "builds", "hls")

# The platform's fabric clocks as they appear in the timing report.
CLOCKS = {"clk_out1_u96v2_sbc_base_clk_wiz_0_0": 150, "clk_out2_u96v2_sbc_base_clk_wiz_0_0": 300}

# Builds whose C synthesis folder is not simply <tag with _300 -> _3p3ns>.
HLS_OF = {
    "p8n1_300": "p8n1_3p3ns_cnt16",
    "p8n2_hp02_300": "p8n2_3p3ns_storefix",
    "p8n2_hp01_150": "p8n2_6p6ns",
    "p8n2_hp02_150": "p8n2_6p6ns",
    "p8n1_rd_300_failed": "p8n1_rd_3p3ns",
}


def one(pattern, folder):
    hits = sorted(glob.glob(os.path.join(folder, pattern)))
    return hits[0] if hits else None


def timing(path):
    """(clock_mhz, wns, whs, met, design_wns) of the kernel clock in a routed timing summary."""
    if not path:
        return None, None, None, None, None
    text = open(path, errors="replace").read()
    met = "yes" if "All user specified timing constraints are met" in text else "no"
    # Design Timing Summary: the first header that starts with WNS(ns), values two lines down.
    m = re.search(r"^\s+WNS\(ns\)\s+TNS\(ns\).*\n.*\n\s+(-?\d+\.\d+)", text, re.M)
    design_wns = float(m.group(1)) if m else None
    # Per-clock table: "<clock>  WNS  TNS  failing  total  WHS ..."; the kernel runs on the
    # faster of the two fabric clocks that has paths (clk_out2 at 300 MHz, else clk_out1).
    found = {}
    for name, mhz in CLOCKS.items():
        m = re.search(r"^\s*" + re.escape(name) + r"\s+(-?\d+\.\d+)\s+\S+\s+\d+\s+(\d+)\s+(-?\d+\.\d+)", text, re.M)
        if m and int(m.group(2)) > 0:
            found[mhz] = (float(m.group(1)), float(m.group(3)))
    if not found:
        return None, None, None, met, design_wns
    mhz = max(found)
    return mhz, found[mhz][0], found[mhz][1], met, design_wns


def util(path):
    """LUT, REG, BRAM, DSP of the krnl_fc row in a kernel utilization report."""
    if not path:
        return [None] * 4
    for line in open(path, errors="replace"):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 6 and cells[1] == "krnl_fc":
            # | Name | LUT | LUTAsMem | REG | BRAM | DSP |, each "value [ pct%]"
            v = [int(c.split()[0]) for c in cells[2:7]]
            return [v[0], v[2], v[3], v[4]]
    return [None] * 4


def main():
    rows = []
    for folder in sorted(glob.glob(os.path.join(ROUTED, "*"))):
        tag = os.path.basename(folder)
        clk, wns, whs, met, dwns = timing(one("*timing_summary_routed.rpt", folder))
        lut, reg, bram, dsp = util(one("*kernel_util_routed.rpt", folder))
        hls = HLS_OF.get(tag, tag.replace("_300", "_3p3ns"))
        rows.append({
            "tag": tag, "clock_mhz": clk, "wns_ns": wns, "whs_ns": whs, "wns_design_ns": dwns, "timing_met": met,
            "lut": lut, "reg": reg, "bram": bram, "dsp": dsp,
            "hls_dir": hls if os.path.isdir(os.path.join(HLS, hls)) else "",
        })
    out = os.path.join(ROOT, "data", "builds", "builds.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(",".join("" if v is None else str(v) for v in r.values()))
    print(f"{len(rows)} builds written to {os.path.relpath(out, ROOT)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
