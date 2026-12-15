#!/usr/bin/env python3
"""
Quantization accuracy of the four storage formats on a real LLM matrix.

Uses the quantizers of sw/fc_ref.py, so the numbers are for exactly the formats the kernel reads
(fp32, int16 and int8 per-row symmetric, int4 per group of 128 with a uint8 relative scale).

For each format and each of several x vectors it reports, against the fp64 result y_ref = W x:
  weight-only  rel L2 and max element error with W quantized and x kept in fp32
               (what the weight format alone costs)
  full path    the same with x also quantized to int8, which is what the hardware computes
               (the int formats multiply int8 x; fp32 uses fp32 x, so it is exact by definition)
Max element error is max_r |y_r - y_ref_r| / rms(y_ref), i.e. in units of the output's own scale
(the same scale the host's fp32 check uses).

Usage
    python3 sw/llama_accuracy.py --npy W.npy [--name "Llama-2-7B layer 0 q_proj"] [--md data/analysis/llama_accuracy.md]
    python3 sw/llama_accuracy.py --safetensors shard.safetensors --tensor model.layers.0.self_attn.q_proj.weight
Caveat printed with the table: x is synthetic (Gaussian with a few x8 outlier channels), not a real
hidden state, so the full-path numbers depend on that choice; the weight-only numbers do not.
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fc_ref as F

SEEDS = [18643, 1, 2, 3, 4]


def dequantized(W):
    """Dequantized weight matrices (float64) of the integer formats, as the kernel's formats store them."""
    out = {}
    for bits, name in ((16, "int16"), (8, "int8")):
        q, scale = F.quant_rows_sym(W, bits)
        out[name] = q.astype(np.float64) * scale[:, None]
    q4, s_u8, rowscale = F.quant_int4_grouped(W)
    n = W.shape[0]
    ng = n // F.GROUP
    eff = s_u8.astype(np.float64) * rowscale[:, None]                      # per-group scale, [n, ng]
    out["int4"] = (q4.astype(np.float64).reshape(n, ng, F.GROUP) * eff[:, :, None]).reshape(n, n)
    return out


def errs(y, y_ref):
    rms = float(np.sqrt(np.mean(y_ref ** 2)))
    return F.rel_l2(y, y_ref), float(np.max(np.abs(y - y_ref)) / rms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy")
    ap.add_argument("--safetensors")
    ap.add_argument("--tensor")
    ap.add_argument("--name", default=None, help="label for the table")
    ap.add_argument("--md", help="also write the table as markdown")
    args = ap.parse_args()
    if args.npy:
        W = np.load(args.npy).astype(np.float32)
        label = args.name or os.path.basename(args.npy)
    elif args.safetensors:
        from safetensors import safe_open
        with safe_open(args.safetensors, framework="np") as f:
            W = f.get_tensor(args.tensor).astype(np.float32)
        label = args.name or f"{os.path.basename(args.safetensors)}:{args.tensor}"
    else:
        sys.exit("give --npy or --safetensors")
    n = W.shape[0]
    assert W.shape == (n, n) and n % F.GROUP == 0
    deq = dequantized(W)
    W64 = W.astype(np.float64)

    res = {k: {"w_l2": [], "w_max": [], "f_l2": [], "f_max": []} for k in deq}
    for seed in SEEDS:
        x = F.make_x(n, seed=seed)
        y_ref = W64 @ x.astype(np.float64)
        x8, sx = F.quant_x_int8(x)
        xq = x8.astype(np.float64) * sx
        for k, Wd in deq.items():
            l2, mx = errs(Wd @ x.astype(np.float64), y_ref); res[k]["w_l2"].append(l2); res[k]["w_max"].append(mx)
            l2, mx = errs(Wd @ xq, y_ref); res[k]["f_l2"].append(l2); res[k]["f_max"].append(mx)
    xonly = []
    for seed in SEEDS:
        x = F.make_x(n, seed=seed)
        x8, sx = F.quant_x_int8(x)
        xonly.append(errs(W64 @ (x8.astype(np.float64) * sx), W64 @ x.astype(np.float64)))

    def fmt(v):
        return f"{np.median(v):.2e} ({np.min(v):.1e} to {np.max(v):.1e})"

    head = ["format", "bytes/weight", "weight-only rel L2", "weight-only max err", "full path rel L2", "full path max err"]
    rows = [["fp32", "4", "0 (reference)", "0", "0 (fp32 x)", "0"]]
    bpw = {"int16": "2", "int8": "1", "int4": "0.508"}
    for k in ("int16", "int8", "int4"):
        r = res[k]
        rows.append([k, bpw[k], fmt(r["w_l2"]), fmt(r["w_max"]), fmt(r["f_l2"]), fmt(r["f_max"])])
    lines = [f"Matrix: {label}, {n}x{n}; x: {len(SEEDS)} synthetic vectors (median, range). "
             f"Max err = max |y - y_ref| / rms(y_ref).", ""]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join("---" for _ in head) + "|")
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    xo = [e[0] for e in xonly]
    lines += ["", f"int8 activations alone (fp32 W, int8 x): rel L2 {np.median(xo):.2e}; this is the floor shared by every "
              "integer format's full path.",
              f"int4 weight-only error is {np.median(res['int4']['w_l2'])/np.median(res['int8']['w_l2']):.1f}x the int8 weight-only error; "
              f"int8 is {np.median(res['int8']['w_l2'])/np.median(res['int16']['w_l2']):.0f}x int16.",
              "Caveat: x is synthetic (Gaussian, a few x8 outlier channels), not a real hidden state, and this is one matrix; "
              "the weight-only columns do not depend on x's distribution beyond its scale."]
    text = "\n".join(lines)
    print(text)
    if args.md:
        with open(args.md, "w") as f:
            f.write(text + "\n")
        print(f"\nwritten to {args.md}")


if __name__ == "__main__":
    main()
