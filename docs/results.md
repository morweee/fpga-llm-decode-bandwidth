# Results

Every number below comes from a file in `data/`. Board numbers are medians over five runs unless
stated otherwise; build numbers are from the post-route reports.

## Setup

| | |
|---|---|
| Board | Avnet Ultra96-V2: Zynq UltraScale+ ZU3EG (`xczu3eg-sbva484-1-i`), 4 ARM Cortex-A53, 2 GB LPDDR4 |
| Memory peak | 32 data pins x 1066 Mbps = **4.264 GB/s** (Ultra96-V2 Hardware User Guide, section 5.2) |
| Tools | Vitis 2023.2 kernel flow, platform `u96v2_sbc_base_2023_2`, XRT with the OpenCL C++ API on the host |
| Kernel clock | 300 MHz (platform clock 1) for every grid point; 150 MHz for the first three builds |
| Layer | y = W x, W is 4096 x 4096, batch 1, x quantized to int8 for the integer formats |
| Fabric ports | the kernel's AXI masters connect to the PS high-performance ports HP0..HP3, each at most 128 bits wide (`data/platform/platforminfo_u96v2.txt`) |

**Weight formats** (`sw/fc_ref.py` writes them in the exact byte layout the kernel reads):

| format | bytes per weight | bytes per inference | quantization |
|---|---|---|---|
| fp32 | 4 | 67,108,864 | none |
| int16 | 2 | 33,554,432 | symmetric, one scale per row |
| int8 | 1 | 16,777,216 | symmetric, one scale per row |
| int4 | 0.508 | 8,519,680 | symmetric, one uint8 scale per group of 128, two weights per byte |

**Measurement protocol** (`hw/fc_host.cpp`, `scripts/run_point.sh`):

1. The weights are placed in DRAM once, in the design's storage format.
2. One warm-up kernel call, then 20 timed calls. Each call runs 100 inferences back to back inside
   the kernel, which amortizes the 0.24–0.38 ms launch cost; latency = call time / 100. The timer
   stops after `q.finish()`.
3. A run reports the median of its 20 calls; a design point reports the median of five runs, with
   the min and max.
4. Every run checks the kernel's output against the C++ reference (bit exact for integer formats,
   1e-4 for fp32) and against the fp64 result.
5. Four ARM threads run the same layer on the same packed data as the baseline.
6. Each CSV row records the xclbin's md5, the clock and the board load, so a number can be traced to
   its bitstream.

**Model.** time = bytes / min(port capacity, memory limit), with port capacity = ports x port width x
clock. The memory limit is the only fitted constant; 2.33 GB/s is the value measured on int8.

## The grid: 13 design points

`data/board/2026-12-01/results.csv`; the int8 128-bit points were measured on 2026-11-19
(`data/board/2026-11-19/`).

### Time per inference (ms)

| | 1 x 32-bit | 1 x 64-bit | 1 x 128-bit | 2 x 128-bit |
|---|---|---|---|---|
| fp32 | 55.928 | 28.347 | 27.608 | not built |
| int16 | 27.967 | 14.026 | 13.876 | not built |
| int8 | 13.986 | 7.052 | 7.196 | 7.201 |
| int4 | 7.104 | 3.609 | 3.933 | not built |

Five of five runs passed at every point; the spread (max − min) / median is 0.000% to 0.034%.

### Delivered bandwidth (GB/s, with the share of what the port can carry)

| | 1 x 32-bit (1.2) | 1 x 64-bit (2.4) | 1 x 128-bit (4.8) | 2 x 128-bit (9.6) |
|---|---|---|---|---|
| fp32 | 1.200 (100%) | 2.367 (99%) | 2.431 (51%) | |
| int16 | 1.200 (100%) | 2.392 (100%) | 2.418 (50%) | |
| int8 | 1.200 (100%) | 2.379 (99%) | 2.331 (49%) | 2.330 (24%) |
| int4 | 1.199 (100%) | 2.361 (98%) | 2.166 (45%) | |

As a share of the 4.264 GB/s peak: 28% on the 32-bit port, 55–56% on the 64-bit port, 51–57% on the
128-bit port.

### Against the model

With the memory limit at 2.33 GB/s (`data/analysis/grid_vs_model.md`, `sw/analyze.py`):

| | 1 x 32-bit | 1 x 64-bit | 1 x 128-bit | 2 x 128-bit |
|---|---|---|---|---|
| fp32 | −0.6% | −1.6% | −4.1% | |
| int16 | −0.6% | −2.6% | −3.6% | |
| int8 | −0.6% | −2.1% | −0.1% | 0.0% |
| int4 | −0.5% | −1.3% | +7.6% | |

![Model and measured points, and the bandwidth of every board run](figures/grid_vs_model.png)

All 13 points are within 8%, 12 of them within 4.1%. The larger formats run up to 4% faster than a
2.33 GB/s limit allows, so the real limit for long read streams is a little higher (see the write
cost below).

## Memory limit tests (int8, one 128-bit port unless stated)

Each test changes one thing and keeps the int8 layer, so the bytes stay fixed at 16.8 MB.

| test | ms | GB/s | reading | data |
|---|---|---|---|---|
| 150 MHz kernel clock (port carries 2.4 GB/s) | 7.909 | 2.12 | 88% of the port | `data/board/2026-10-25/run_p8_n1_b16_t1.log` |
| 2 x 128-bit at 150 MHz, HP0 + HP1 | 7.365 | 2.28 | +7% for twice the port capacity | `run_p8_n2_b16_t1.log` |
| 2 x 128-bit at 150 MHz, HP0 + HP2 | 7.368 | 2.28 | the port pairing does not matter | `run_p8_n2_hp02_t1.log` |
| **300 MHz kernel clock** (port carries 4.8 GB/s) | **7.196** | **2.33** | +9% for twice the clock | `data/board/2026-11-19/` |
| 2 x 128-bit at 300 MHz, HP0 + HP2 | 7.201 | 2.33 | no change | `data/board/2026-11-19/` |
| bursts of 256 beats, 64 reads outstanding (default 64 and 16) | 7.192 | 2.33 | no change | build `p8n1_b256o64_300` |
| read-only probe: sums the words, no multiply (`hw/krnl_rd.cpp`) | 7.192 | 2.33 | the arithmetic costs nothing | build `p8n1_rd_300` |
| memory clock from the registers (`devmem`) | | | DPLL 1066.67 MHz, `DDR_CTRL` divider 4: 1066 Mbps per pin, as documented (our decoding of the registers, not checked against the register reference) | `data/board/2026-12-01/ddr_clock_check.txt` |

Clock, port count, port pairing, burst length, outstanding reads and the compute pipeline are all
ruled out as the cause of the limit. What remains is inside the PS: the DDR controller and the
interconnect between the HP ports and it, which the fabric cannot observe.

## The fabric and the ARM cores share one limit

`fc_host` can run ARM reader threads during the kernel calls (7th argument; results in
`data/board/2026-12-01/results_concurrent.csv`). Each thread reads the host's copy of the weights,
far larger than the caches, so every pass goes to DRAM.

| kernel design | kernel alone | ARM alone (4 threads) | kernel, shared | ARM, shared | sum |
|---|---|---|---|---|---|
| int8, 2 x 128-bit | 2.327 | 2.093 | 2.315 (99.5%) | 0.009 | 2.325 |
| int8, 1 x 128-bit, read-only probe | 2.333 | | 1.921 (82%) | 0.286 | 2.207 |
| int8, 1 x 128-bit, burst 256 | 2.333 | | 1.921 (82%) | 0.284 | 2.205 |
| int8, 1 x 64-bit | 2.379 | | 2.012 (85%) | 0.390 | 2.402 |
| int8, 1 x 32-bit | 1.200 | 2.11 | 1.199 (99.9%) | 1.222 | 2.421 |

All values in GB/s. The total never exceeds 2.42 GB/s: the fabric and the ARM draw from one limit.
How it is divided depends on the fabric side: two fabric ports leave the ARM cores under 10 MB/s,
one port leaves them 0.3–0.4 GB/s, and a 32-bit port (limited by itself to 1.2 GB/s) leaves them the
rest. The arbitration rule that produces this split is not known.

## Why int4 and int8 are slower on a 128-bit port than on a 64-bit port

A likely cause, from the synthesis reports and a fit; not yet confirmed by a build.

The "Inferred Burst Summary" of each C synthesis report (`data/builds/hls/<tag>/csynth.rpt`) shows
whether the 4096 results of an inference are written as bursts:

| builds | y and the bundle it shares | y written as |
|---|---|---|
| every 128-bit build | 32- or 64-bit y on a 128-bit bundle | one write per row |
| fp32 on the 64-bit port | 32-bit y on a 64-bit bundle | one write per row |
| int4, int8, int16 on the 64-bit port | 64-bit y on a 64-bit bundle | bursts of 16 |
| every 32-bit build | y on its own bundle | bursts of 16 |

Where y is narrower than its bundle, HLS does not group the writes. The four 128-bit times fit
time = bytes / 2.472 GB/s + 0.417 ms, i.e. about 102 ns per row write. Using that term everywhere
(divided by 16 where the writes are grouped):

time = max(bytes / port capacity, bytes / 2.472 GB/s) + 0.417 ms (0.026 ms with grouped writes)

| measured / predicted ms | 1 x 32-bit | 1 x 64-bit | 1 x 128-bit |
|---|---|---|---|
| fp32 | 55.928 / 55.950 | 28.347 / 28.379 | 27.608 / 27.559 |
| int16 | 27.967 / 27.988 | 14.026 / 14.007 | 13.876 / 13.988 |
| int8 | 13.986 / 14.007 | 7.052 / 7.017 | 7.196 / 7.203 |
| int4 | 7.104 / 7.126 | 3.609 / 3.576 | 3.933 / 3.863 |

All 12 single-port points are within 1.8% (the plain model: within 7.6%). The fp32 64-bit point was
not part of the fit and agrees: it is 0.385 ms slower than its port alone, while the three 64-bit
points with grouped writes are only 0.045–0.062 ms slower. If this holds, the memory limit for a pure
read stream is about 2.47 GB/s (58% of peak), and a 128-bit build with y on its own bundle should run
int4 near 3.47 ms and int8 near 6.81 ms. That build has not been made.

## Accuracy on a real model matrix

`sw/llama_accuracy.py`, table in `data/analysis/llama_accuracy.md`. Matrix: Llama-2-7B, layer 0,
`self_attn.q_proj` (4096 x 4096, fp16 converted to fp32). Error is the relative L2 error of y against
the fp64 result, median over five input vectors.

| format | weights only | full path (int8 x) |
|---|---|---|
| fp32 | 0 (reference) | 0 |
| int16 | 0.01% | 3.7% |
| int8 | 2.8% | 4.7% |
| int4 (groups of 128) | 22% | 22% |

Quantizing x to int8 alone costs 3.7%, a floor shared by every integer format. The inputs are
synthetic (Gaussian with a few large outlier channels), not real hidden states, and this is one
matrix with plain round-to-nearest quantization.

## Best points and the ARM baseline

| format | fastest time | on port | output error | 4 ARM cores, same data | FPGA speed-up |
|---|---|---|---|---|---|
| fp32 | 27.61 ms | 1 x 128-bit | reference | 38.9 ms | 1.4x |
| int16 | 13.88 ms | 1 x 128-bit | 0.01% | 14.8 ms | 1.07x |
| int8 | **7.05 ms** | 1 x 64-bit | 2.8% | 7.9–8.0 ms | 1.1x |
| int4 | 3.61 ms | 1 x 64-bit | 22% | 31.2 ms | 8.6x |

int8 on one 64-bit port is the best point once accuracy counts; int4 is twice as fast but its error
is too large without a better quantizer. The FPGA's lead over the ARM is small wherever both are
memory-bound (fp32 to int8); at int4 the ARM baseline unpacks nibbles in a plain scalar loop and
is limited by the unpacking rather than the memory; a NEON implementation would likely narrow the gap.

## Resources and timing

`data/builds/builds.csv` (from `sw/collect_builds.py`). All builds at 300 MHz met timing after
routing, with design-wide setup slack from +0.008 to +0.360 ns. The read-only probe's first try
missed by 0.007 ns in a platform clock-crossing path, not in the kernel, and passed with a different
Vivado implementation strategy.

| post-route LUT / DSP | 1 x 32-bit | 1 x 64-bit | 1 x 128-bit | 2 x 128-bit |
|---|---|---|---|---|
| fp32 | 4,570 / 17 | 5,033 / 20 | 6,273 / 26 | |
| int16 | 3,348 / 16 | 3,218 / 18 | 3,480 / 22 | |
| int8 | 3,471 / 17 | 3,408 / 20 | 4,512 / 25 | 9,447 / 50 |
| int4 | 3,807 / 25 | 4,388 / 33 | 4,944 / 33 | |

The largest design uses 17% of the LUTs and 14% of the DSPs available to the kernel (56,340 LUTs,
360 DSPs), so logic is never what limits this layer.

## What is not explained, and what was not done

- Why the LPDDR4 stops at 57% of its peak. Every fabric-side setting is ruled out; the DDR controller
  configuration is the remaining suspect.
- The rule that divides the memory between the fabric and the ARM cores.
- The per-row write cost above has no confirming build.
- Not built: 2 x 64-bit (would test whether two narrow ports match one wide one), the HPC0 port,
  write-only traffic, rows alternated between engines (code and laptop tests exist, `ALT_ROWS=1`),
  and the 2 x 128-bit column for fp32, int16 and int4.
- One board, one memory chip.
