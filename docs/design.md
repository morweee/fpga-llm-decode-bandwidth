# Design

## Goal of the kernel

The kernel exists to measure memory, so it is built to be **memory-bound by construction**: the
compute side always keeps up with one port beat per clock, and the weights are read as one unbroken
stream. Anything that slows the kernel down then has to come from the memory path, which is the
thing under study.

The weights (8.5 to 67 MB) do not fit the ZU3EG's 0.9 MB of on-chip RAM, so every inference is a
full pass over DRAM. Only x (4 KB to 16 KB) is kept on chip.

## Knobs

One source file, `hw/krnl_fc.cpp`, builds every design point. The knobs are compile-time macros, set
with `-D` flags (`hw/fc_params.h`):

| macro | values | meaning |
|---|---|---|
| `PREC_BITS` | 32, 16, 8, 4 | weight storage format: fp32, int16, int8, int4 in groups of 128 |
| `NPORTS` | 1..4 | number of DRAM ports streaming weights in parallel, one engine each |
| `PORT_BYTES` | 4, 8, 16 | width of each port: 32, 64 or 128 bits |
| `AXI_BURST`, `AXI_OUTSTANDING` | default 64, 16 | AXI read burst length and reads in flight |
| `ALT_ROWS` | 0, 1 | rows in contiguous blocks per port (0) or alternated between ports (1) |
| `RD_ONLY` (+ `RD_ROW_STRIDE`, `RD_BEAT_OFFSET`) | 0, 1 | build the read-only probe `krnl_rd.cpp` instead, with optional read patterns |

Build tags follow the knobs: `p8n1_b8_300` is int8 (`p8`), one port (`n1`), 8-byte port (`b8`),
300 MHz.

## Structure

```
                 krnl_fc (DATAFLOW): one engine per port, all running at once
  ┌──────────────────────────────── engine p ─────────────────────────────────┐
  │                                                                            │
  │  m_axi gmem<p> ──► fc_load ──ws FIFO──► fc_compute ──ys FIFO──► fc_store ──► m_axi
  │   (W, x)          W: one flat         x in partitioned BRAM;    one result
  │                   burst stream,       per beat: unpack LANES    per row
  │                   1 beat / clock      weights, multiply, tree
  │                   x: forwarded ─xs─►  reduce, accumulate        (y)
  └────────────────────────────────────────────────────────────────────────────┘
```

**fc_load** reads the port's whole block of rows as a single sequential loop, one beat per clock.
Reading row by row would end a burst at every row boundary and pay the DRAM round trip
(about 76 cycles on this board for a dependent read) 4096 times per inference, about 2 ms, which
is the entire int4 budget. One flat loop lets HLS issue back-to-back bursts. x also passes through
this process, because HLS allows only one process per m_axi bundle to read inside a dataflow region.

**fc_compute** holds x in an array partitioned cyclically by `LANES`, so each lane reads its own
bank. `LANES` = port bits / weight bits (4 for fp32 on a 128-bit port, 32 for int4), and all lanes
are unrolled, so a beat is consumed every clock (II = 1) for every format and width. Integer lanes
multiply int8 x by the weight and sum into an int64 accumulator; int4 rows carry 32 one-byte group
scales in a header that the loop latches before the data beats.

**fc_store** writes one result per row: the raw integer accumulator for the integer formats (the host
applies the row scale and the x scale), or the float sum for fp32.

**n_iter** repeats the whole inference inside one kernel call, so the 0.24–0.38 ms launch cost is
paid once per 100 inferences; the host divides by n_iter.

## Getting to 300 MHz

The platform offers fixed clocks only (75, 100, 150, 200, 300, 400, 600 MHz). At 150 MHz, one 128-bit
port carries 2.4 GB/s, about the same as the memory limit, so the two could not be told apart. 300 MHz
was needed. The HLS target was 3.3 ns with 27% uncertainty. Four changes got every build there:

| problem | cause | fix | result |
|---|---|---|---|
| compute loop estimated at 2.74 ns against a 2.41 ns budget | the beat counter `b = last ? 0 : b + 1` was a 32-bit compare, add and select in one cycle, a loop-carried recurrence HLS cannot pipeline deeper | 16-bit counter compared with a precomputed `last_b` (the longest row is 4096 beats) | 415 MHz estimated; routed WNS +0.156 ns at 300 MHz |
| two-port kernel estimated at 296 MHz | HLS flattened the store loops of the second engine, putting a 31-bit row counter's compare, select and add in one cycle | 16-bit row counter and `LOOP_FLATTEN off` on `store_rows` | 415 MHz; costs about 72 cycles of pipeline refill per inference (<0.01%) |
| fp32 kernel estimated at 229 MHz | accumulating one float per beat chains two floating-point adds in one cycle | 16 interleaved partial sums: partial k takes beats k, k+16, k+32, ..., so each fadd has 16 cycles; `fc_store` adds the 16 partials as a tree | 377 MHz, still one beat per clock (8 partials gave II = 2) |
| first 32-bit port build: 156 ms instead of 14 ms | the 64-bit y shared the 32-bit weight bundle, widening it to 64 bits, and HLS then read the weights without bursts | on ports narrower than 8 bytes, y gets its own bundle `gmemy<p>`, linked to the same DRAM port | 13.99 ms, 99.97% of the port |

Every 300 MHz build in `data/builds/` met timing after routing (the read-only probe on its second
try, with a different Vivado strategy); see `data/builds/builds.csv`.

## The read-only probe

`hw/krnl_rd.cpp` keeps krnl_fc's name, arguments and port structure, so the host, the link
configuration and the run script work unchanged. Each engine streams its rows exactly as krnl_fc
does but only adds up the 32-bit words of each row and writes `(sum) & 0xFFFFFF` as a checksum.
There are no multipliers, no x buffer and no unpacking, and because every word feeds the checksum HLS
cannot drop a read. It runs at the same 7.192 ms as the full kernel, which shows the compute pipeline
costs nothing. `RD_ROW_STRIDE` and `RD_BEAT_OFFSET` change the read order and the address alignment;
those patterns pass the laptop tests but were not built.

## Host program

`hw/fc_host.cpp` (OpenCL C++ API on XRT) allocates one buffer per kernel argument, so each port's
rows can live behind its own HP port. Two details matter:

- **Bind before mapping.** Each buffer is passed to `setArg` before it is first mapped, so XRT
  allocates it in the memory bank the xclbin connects to that argument. Mapping first made XRT guess a
  bank, which happened to work for HP0 + HP1 and failed for HP0 + HP2.
- **ARM readers alongside the kernel.** With the 7th argument set, a second phase repeats the timed
  calls while ARM threads read the host's copy of the weights (`hw/fc_concurrent.h`), and reports the
  kernel's and the ARM's bandwidth separately. This logic is tested on a laptop with a fake kernel
  (`make test-conc`).

## Verification

- `sw/fc_ref.py` quantizes W and x and writes the byte streams the kernel reads, plus the exact
  integer accumulators the hardware must produce and the fp64 result.
- The kernel source compiles as plain C++ (unknown pragmas are ignored, `hls::stream` falls back to a
  small FIFO in `hw/hls_stream_stub.h`). `make test` runs it in 32 configurations (4 formats x 1–4
  ports x 32- and 128-bit) against the C++ and Python references, bit exact; `test-alt`, `test-rd`
  and `test-conc` add 72 more.
- On the board every run checks the output against the C++ reference and reports the relative error
  against the fp64 result.
