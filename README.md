# How close can a small FPGA get to its DRAM limit on an LLM decode step?

[![tests](https://github.com/morweee/fpga-llm-decode-bandwidth/actions/workflows/test.yml/badge.svg)](https://github.com/morweee/fpga-llm-decode-bandwidth/actions/workflows/test.yml)

A memory-bandwidth study on the AMD Zynq UltraScale+ ZU3EG (Avnet Ultra96-V2, 2 GB LPDDR4), using a
batch-1 fully connected layer as the probe. One HLS kernel, four weight precisions, four memory-port
widths, 13 design points measured on the board.

**Built with:** Vitis HLS 2023.2 · Vivado · C++ · OpenCL / XRT · Python · Zynq UltraScale+ (Ultra96-V2)

**In short:**

- **Port-limited below 2.4 GB/s.** A 32- or 64-bit kernel port delivers 98–100% of what it can carry.
- **Memory-limited above it.** The LPDDR4 stops near **2.4 GB/s, 57% of its 4.26 GB/s peak**, whatever
  the kernel does: a second port, longer bursts, more reads in flight, or no arithmetic at all. The
  ARM cores share the same limit.
- **A two-term model,** time = bytes / min(port capacity, memory limit), predicts all 13 points
  within 8%.

![Latency per inference against memory-port capacity for the four weight formats](docs/figures/latency_vs_port.png)

## The problem

Generating one token with a large language model multiplies every weight matrix by one vector.
For a 4096 x 4096 layer, y = W x, that is 16.8 million weights, each read once and used once:
2 operations per weight, so the run time is set by how fast the weights come out of memory, not by
the arithmetic. We use that layer to ask two questions:

1. How much of the board's DRAM bandwidth can the FPGA fabric actually get, and which access
   settings change it?
2. How do weight precision (fp32, int16, int8, int4) and port width (1 x 32 to 2 x 128-bit) trade
   latency against output accuracy?

## Results

Milliseconds per inference, median of 5 runs (each run: 20 calls of 100 inferences), 300 MHz kernel
clock. Every run passed the output check against the software reference; the run-to-run spread is
under 0.04% at every point.

| weights | 1 x 32-bit (1.2 GB/s) | 1 x 64-bit (2.4 GB/s) | 1 x 128-bit (4.8 GB/s) | 2 x 128-bit (9.6 GB/s) |
|---|---|---|---|---|
| fp32, 67.1 MB | 55.928 | 28.347 | 27.608 | not built |
| int16, 33.6 MB | 27.967 | 14.026 | 13.876 | not built |
| int8, 16.8 MB | 13.986 | **7.052** | 7.196 | 7.201 |
| int4, 8.5 MB | 7.104 | 3.609 | 3.933 | not built |

- **Half the bytes, half the time** in every column: the time follows the weight size.
- **Wider stops helping at 64 bits.** A 128-bit port could carry 4.8 GB/s and gets 2.17–2.43 GB/s; a
  second 128-bit port changes nothing (7.201 vs 7.196 ms).
- **The limit is not in the kernel.** Raising the clock from 150 to 300 MHz gained 9%; after that, a
  second port, 4x longer bursts, 4x more reads in flight and a read-only kernel with no multipliers
  all land within 0.1% of 7.196 ms.
- **Fabric and ARM share it.** With four ARM cores reading at the same time, the total stays at
  2.2–2.4 GB/s; how it is split depends on the number of fabric ports.
- **Accuracy bounds the choice.** On a real Llama-2-7B weight matrix, int8 costs 2.8% output error
  and int4 22%. The best usable point is **int8 on one 64-bit port, 7.05 ms per inference**, 1.1x
  faster than four ARM Cortex-A53 cores on the same data (8.6x for int4, where the ARM baseline
  unpacks the 4-bit weights in a plain scalar loop).
- **Still open.** Why the memory stops at 57% of its peak; and a likely but unconfirmed cause for
  int4 and int8 being slower on the 128-bit port than on the 64-bit port (one ungrouped write per
  output row, about 0.42 ms per inference).

Full numbers, method and the limit tests: [docs/results.md](docs/results.md).
The submitted report: [docs/report.pdf](docs/report.pdf).

## How the kernel works

One HLS source covers every design point; three compile-time knobs (`PREC_BITS`, `NPORTS`,
`PORT_BYTES`) select the precision and port layout. Each port gets its own engine of three dataflow
stages connected by FIFOs:

```
DRAM --> fc_load ---------> fc_compute --------------> fc_store --> DRAM
         one unbroken       unpack LANES weights,      one result
         burst stream       multiply by x (on chip),   per row
         of W, 1 beat/clk   tree-reduce, accumulate
```

The load stage reads the port's whole block of rows as one flat stream, so bursts never stop at a
row boundary, and the compute stage is sized to consume one beat per clock (II = 1). The kernel is
therefore memory-bound by construction, which is what makes it a bandwidth probe. Every build met
timing at 300 MHz after place and route; getting there took narrower loop counters on the critical
path and a 16-way interleaved accumulator for fp32. Details: [docs/design.md](docs/design.md).

## Repository layout

| path | contents |
|---|---|
| `hw/` | HLS kernel (`krnl_fc.cpp`), read-only probe (`krnl_rd.cpp`), board host program (`fc_host.cpp`), C++ reference and laptop testbench |
| `sw/` | Python reference and test-vector generator, model comparison, the overview chart, Llama accuracy study, build index |
| `scripts/` | build one design from the command line; run a design on the board; run a whole board session |
| `data/board/` | every board log and the per-run and per-point CSVs, by session date |
| `data/builds/` | C synthesis and post-route reports of every build; `builds.csv` indexes them |
| `data/analysis/` | model comparison table and the accuracy table |
| `docs/` | results, design, lessons learned, how to reproduce, the report |
| `vectors/512/` | small test vectors, so the laptop tests run right after cloning |

The code in `hw/` is the code that was measured; only comments have changed since the board runs.

## Run it

On any machine with a C++ compiler (no Vitis, no board):

```sh
cd hw && make test        # the kernel as plain C++: 32 configurations, bit exact against the reference
make test-alt test-rd test-conc   # alternated rows (24), read-only probe (48), ARM-reader logic
```

Regenerate the full-size vectors (needs NumPy), then the analysis:

```sh
python3 sw/fc_ref.py                  # writes vectors/512 and vectors/4096 (about 125 MB)
python3 sw/analyze.py data/board/2026-12-01/results.csv --plot out.png
```

Hardware builds need Vitis 2023.2 and the Ultra96-V2 platform; see [docs/reproduce.md](docs/reproduce.md).

## Team

Term project for 18-643 Reconfigurable Logic at Carnegie Mellon University, Fall 2026, by
Morris Hsieh, Yosen Lin and Ryder Chou.
