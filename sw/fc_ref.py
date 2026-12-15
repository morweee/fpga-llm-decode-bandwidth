#!/usr/bin/env python3
"""
Batch-1 fully connected layer, y = W x: software reference and test-vector generator.

What this script does
  1. Builds (or loads) a 4096x4096 fp32 weight matrix W and an input vector x.
  2. Quantizes W to the four storage formats of the study and x to int8:
        fp32   : 4 bytes/weight, no change
        int16  : per-row symmetric,  2 bytes/weight
        int8   : per-row symmetric,  1 byte/weight
        int4   : per-group-of-128 symmetric, 0.5 byte/weight, packed 2 per byte,
                 plus one uint8 scale per group (32 scale bytes per row, zero
                 padded when n < 4096) = 2080 bytes/row at n = 4096
  3. Computes the fp64 reference y_ref = W x and, for every format, the exact
     integer accumulators the hardware must produce (raw[r] = sum_k q[r,k] x8[k],
     or for int4: sum_g s_g * sum_{k in g} q[r,k] x8[k]).
  4. Reports relative L2 error of each format against y_ref (this sets epsilon),
     bytes moved, and the latency floor at the Ultra96 DRAM peak.
  5. Writes the byte streams in exactly the layout the HLS kernel reads, plus the
     expected results, into vectors/<n>/ for the C++ testbench and the board host.

Memory layout written for every format (little-endian):
  W_<fmt>.bin     : rows 0..n-1 back to back, ROW_BYTES each:
                      fp32  n*4 bytes of float32
                      int16 n*2 bytes of int16
                      int8  n   bytes of int8
                      int4  32 bytes of uint8 group scales, then n/2 bytes of
                            packed nibbles (low nibble = even k, high = odd k)
  x_int8.bin      : int8[n]        x_fp32.bin : float32[n]
  raw_<fmt>.bin   : int64[n] exact accumulators (int formats only)
  rowscale_<fmt>.bin : float64[n]; y[r] = raw[r] * rowscale[r] * sx
  y_ref_f64.bin   : float64[n]  (fp64 dot of fp32 W and fp32 x)
  meta.json       : n, sx, per-format sizes and errors

Usage
  python3 fc_ref.py                 # synthetic LLM-like W, n = 4096
  python3 fc_ref.py --n 512         # small vectors for quick C++ tests
  python3 fc_ref.py --npy W.npy     # a real 4096x4096 tensor saved with numpy
  python3 fc_ref.py --safetensors model-00001-of-0000X.safetensors \
                    --tensor model.layers.0.self_attn.q_proj.weight
"""
import argparse, json, os, sys, time
import numpy as np

GROUP = 128              # int4 group size along a row
DRAM_PEAK = 32 * 1.066e9 / 8   # Ultra96-V2 LPDDR4: 32 bits x 1066 Mbps/pin = 4.26e9 B/s
PORT_BPS = {"1x32b": 0.6e9, "1x64b": 1.2e9, "1x128b": 2.4e9, "2x128b": 4.8e9, "4x128b": 9.6e9}


def make_synthetic_W(n, seed=643):
    """LLM-like weights: heavy-tailed (Student-t, df=4) with std 0.02 and a few
    outlier input channels (x10), which is what makes int4 grouping matter.
    Synthetic: good for bit-exact hardware checks and timing (timing is data
    independent); the accuracy numbers from it are placeholders until a real
    tensor is loaded."""
    rng = np.random.default_rng(seed)
    W = rng.standard_t(4, size=(n, n)).astype(np.float64)
    W *= 0.02 / W.std()
    outlier_cols = rng.choice(n, size=max(1, n // 512), replace=False)
    W[:, outlier_cols] *= 10.0
    return W.astype(np.float32)


def make_x(n, seed=18643):
    """Activations: Gaussian with a few outliers, like a post-norm hidden state."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    x[rng.choice(n, size=max(1, n // 256), replace=False)] *= 8.0
    return x.astype(np.float32)


def quant_x_int8(x):
    sx = float(np.abs(x).max()) / 127.0
    q = np.clip(np.rint(x / sx), -127, 127).astype(np.int8)
    return q, sx


def quant_rows_sym(W, bits):
    """Per-row symmetric quantization to a signed `bits`-bit integer."""
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(W).max(axis=1).astype(np.float64)
    amax[amax == 0] = 1.0
    scale = amax / qmax                       # float64[n]
    q = np.clip(np.rint(W / scale[:, None]), -qmax, qmax)
    dtype = np.int16 if bits == 16 else np.int8
    return q.astype(dtype), scale


def quant_int4_grouped(W):
    """Per-group symmetric int4 with a uint8 relative scale per group.
    Row r: smax_r = largest group scale in the row (float64).
           s_g     = round(255 * scale_g / smax_r)  in 1..255 (uint8)
           eff_g   = s_g / 255 * smax_r
           q       = clip(round(W / eff_g), -8, 7)
    Dequantized weight = q * s_g * (smax_r / 255), so
           y_r = (smax_r/255) * sx * sum_g s_g * sum_{k in g} q x8."""
    n = W.shape[0]
    assert n % GROUP == 0
    ng = n // GROUP
    Wg = W.reshape(n, ng, GROUP).astype(np.float64)
    amax = np.abs(Wg).max(axis=2)              # [n, ng]
    amax[amax == 0] = 1e-12
    gscale = amax / 7.0
    smax = gscale.max(axis=1)                  # [n]
    s_u8 = np.clip(np.rint(255.0 * gscale / smax[:, None]), 1, 255).astype(np.uint8)
    eff = s_u8.astype(np.float64) / 255.0 * smax[:, None]
    q = np.clip(np.rint(Wg / eff[:, :, None]), -8, 7).astype(np.int8).reshape(n, n)
    rowscale = smax / 255.0
    return q, s_u8, rowscale


def pack_int4_rows(q, s_u8):
    """Row stream: 32 uint8 scales, then n/2 bytes of packed nibbles."""
    n = q.shape[0]
    nib = (q.astype(np.int16) & 0xF).astype(np.uint8)       # two's complement nibble
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)   # [n, n/2]
    SCALE_BYTES = 4096 // GROUP                                       # 32, fixed for every n
    assert s_u8.shape[1] <= SCALE_BYTES
    pad = np.zeros((n, SCALE_BYTES - s_u8.shape[1]), dtype=np.uint8)
    rows = np.concatenate([s_u8, pad, packed], axis=1)                # [n, 32 + n/2]
    assert rows.shape[1] == SCALE_BYTES + n // 2
    return np.ascontiguousarray(rows)


def port_rows(n, nports, alt):
    """Global rows owned by each port; mirrors fc_row_offset / fc_row_step in hw/fc_params.h.
    block layout: port p owns [p*rpp, (p+1)*rpp).  alternated: p, p+nports, p+2*nports, ...
    The weight stream is the same natural-order stream either way; only which port reads
    which row (and where its y values land) changes, so no repacking is needed."""
    if alt:
        return [np.arange(p, n, nports) for p in range(nports)]
    rpp = -(-n // nports)
    return [np.arange(min(p * rpp, n), min((p + 1) * rpp, n)) for p in range(nports)]


def check_port_rows(n, nports, alt, raw):
    """Every row is owned exactly once, and per-port slices reassemble the full raw[]."""
    rows = port_rows(n, nports, alt)
    allr = np.concatenate(rows)
    assert len(allr) == n and (np.sort(allr) == np.arange(n)).all(), "rows not partitioned"
    out = np.zeros_like(raw)
    for r in rows:
        out[r] = raw[r]          # what port p writes: y[offset + i*step]
    assert (out == raw).all()
    return [len(r) for r in rows]


def rel_l2(y, y_ref):
    return float(np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--npy", help="load W from a .npy file (fp32/fp16/bf16 saved as float)")
    ap.add_argument("--safetensors", help="load one tensor from a .safetensors shard")
    ap.add_argument("--tensor", help="tensor name inside the safetensors shard")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "vectors"))
    ap.add_argument("--alt-ports", type=int, default=0, metavar="N",
                    help="check the alternated-row layout (ALT_ROWS=1) for N ports and record it in meta.json")
    ap.add_argument("--no-write", action="store_true", help="only print the tables")
    args = ap.parse_args()

    t0 = time.time()
    if args.npy:
        W = np.load(args.npy).astype(np.float32)
        src = args.npy
    elif args.safetensors:
        from safetensors import safe_open
        with safe_open(args.safetensors, framework="np") as f:
            W = f.get_tensor(args.tensor).astype(np.float32)
        src = f"{args.safetensors}:{args.tensor}"
    else:
        W = make_synthetic_W(args.n)
        src = "synthetic (Student-t, std 0.02, outlier columns x10)"
    n = W.shape[0]
    assert W.shape == (n, n), "square weight matrix expected"
    if args.n != n:
        print(f"note: --n {args.n} ignored, tensor is {n}x{n}")
    x = make_x(n)

    # --- reference ---------------------------------------------------------
    y_ref = W.astype(np.float64) @ x.astype(np.float64)
    x8, sx = quant_x_int8(x)
    x8_64 = x8.astype(np.int64)

    results = {}
    y_xonly = W.astype(np.float64) @ (x8_64.astype(np.float64) * sx)
    err_xonly = rel_l2(y_xonly, y_ref)

    # fp32: hardware uses the fp32 weights and fp32 x; y_fp32 computed in fp32 order-agnostic
    y_fp32 = (W.astype(np.float64) @ x.astype(np.float64))      # the kernel's fp32 sum differs by rounding only
    results["fp32"] = dict(row_bytes=4 * n, err=rel_l2(y_fp32, y_ref), stream=W.astype("<f4").tobytes())

    # int16 / int8: per-row symmetric; raw = sum q * x8
    for bits, name in ((16, "int16"), (8, "int8")):
        q, scale = quant_rows_sym(W, bits)
        raw = q.astype(np.int64) @ x8_64
        y = raw.astype(np.float64) * scale * sx
        results[name] = dict(row_bytes=(bits // 8) * n, err=rel_l2(y, y_ref), raw=raw, rowscale=scale,
                             stream=q.astype("<i2" if bits == 16 else "i1").tobytes())

    # int4 grouped
    q4, s_u8, rowscale4 = quant_int4_grouped(W)
    ng = n // GROUP
    gsum = (q4.astype(np.int64).reshape(n, ng, GROUP) * x8_64.reshape(1, ng, GROUP)).sum(axis=2)   # [n, ng]
    raw4 = (gsum * s_u8.astype(np.int64)).sum(axis=1)
    y4 = raw4.astype(np.float64) * rowscale4 * sx
    rows4 = pack_int4_rows(q4, s_u8)
    results["int4"] = dict(row_bytes=rows4.shape[1], err=rel_l2(y4, y_ref), raw=raw4, rowscale=rowscale4,
                           stream=rows4.tobytes())

    # --- report -------------------------------------------------------------
    print(f"W: {n}x{n} from {src}; x: int8 scale sx = {sx:.4e}")
    print(f"{'format':7s} {'bytes/row':>9s} {'total MB':>9s} {'rel L2 err':>11s} "
          f"{'floor@DRAM peak':>16s} {'@85%':>8s} {'1x128b':>8s} {'1x32b':>8s}")
    for name in ("fp32", "int16", "int8", "int4"):
        r = results[name]
        total = r["row_bytes"] * n
        r["total_bytes"] = total
        ms = lambda bps: 1e3 * total / bps
        print(f"{name:7s} {r['row_bytes']:9d} {total/1e6:9.2f} {r['err']:11.3e} "
              f"{ms(DRAM_PEAK):13.2f} ms {ms(0.85*DRAM_PEAK):8.2f} {ms(2.4e9):8.2f} {ms(0.6e9):8.2f}")
    print(f"int8 activations alone (fp32 W, int8 x): rel L2 err {err_xonly:.3e}  <- floor shared by all int formats")
    print(f"DRAM peak used: {DRAM_PEAK:.3e} B/s (LPDDR4 x32 @ 1066 Mbps/pin, Ultra96-V2 HW guide 5.2)")
    print("Lanes (weights per clock) needed to keep up with the DRAM peak at 150 MHz: "
          + ", ".join(f"{k} {DRAM_PEAK/150e6/b:.1f}" for k, b in (("fp32", 4), ("int16", 2), ("int8", 1), ("int4", 0.5))))

    if args.alt_ports:
        for nm in ("int16", "int8", "int4"):
            counts = check_port_rows(n, args.alt_ports, True, results[nm]["raw"])
        print(f"alternated rows, {args.alt_ports} ports: rows per port {counts}, partition and reassembly OK")

    if args.no_write:
        return
    out = os.path.join(args.out, str(n))
    os.makedirs(out, exist_ok=True)
    x8.astype("i1").tofile(os.path.join(out, "x_int8.bin"))
    x.astype("<f4").tofile(os.path.join(out, "x_fp32.bin"))
    y_ref.astype("<f8").tofile(os.path.join(out, "y_ref_f64.bin"))
    meta = dict(alt_rows_ports=args.alt_ports, n=n, sx=sx, source=src, group=GROUP, err_int8_x_only=err_xonly, formats={})
    for name, r in results.items():
        with open(os.path.join(out, f"W_{name}.bin"), "wb") as f:
            f.write(r["stream"])
        if "raw" in r:
            r["raw"].astype("<i8").tofile(os.path.join(out, f"raw_{name}.bin"))
            r["rowscale"].astype("<f8").tofile(os.path.join(out, f"rowscale_{name}.bin"))
        meta["formats"][name] = dict(row_bytes=r["row_bytes"], total_bytes=r["total_bytes"], rel_l2_err=r["err"])
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote vectors to {out}  ({time.time()-t0:.1f} s)")


if __name__ == "__main__":
    main()
