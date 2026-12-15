# Lessons learned

Things that cost us time with Vitis HLS 2023.2, Vitis, XRT and the Ultra96-V2, roughly in order of
how much.

## Method

- **Separate the two limits before sweeping.** At the platform's default 150 MHz, one 128-bit port
  carries 2.4 GB/s, about what the memory delivers, so "port-limited" and "memory-limited" predicted
  the same times. Raising the clock to 300 MHz first made the knee visible.
- **Measure the ceiling first, then the grid.** One cheap design (int8, one port) answered most
  questions: clock, port count, bursts, outstanding reads and a read-only kernel all came back at the
  same 2.33 GB/s before the other 12 points were built.
- **Script the builds from the first day.** A full build (synthesis, link, package) takes about
  25 minutes. The IDE runs one at a time; `scripts/build_point.sh` runs three at once from an ssh
  session and keeps every report.
- **Record the bitstream with the number.** Each CSV row carries the xclbin's md5, so a timing can be
  traced to the exact build after the fact.

## HLS

- **Read the interface section of the synthesis report, not only timing.** A 64-bit output sharing a
  bundle with 32-bit weights silently widened the bundle, HLS stopped inferring read bursts, and the
  design ran 11x slower on the board while meeting timing. The "Inferred Burst Summary" said so.
- **Narrow your loop counters.** A loop-carried counter (compare, add, wrap) is a one-cycle
  recurrence HLS cannot pipeline deeper. Going from `int` to `uint16_t` moved the estimate from 365 to
  415 MHz. Watch for HLS flattening nested loops, which puts the outer counter on that path too
  (`LOOP_FLATTEN off`).
- **Floating-point accumulation needs interleaving.** One float accumulator per beat chains fadds in
  one cycle. Rotating among 16 partial sums, with a `DEPENDENCE` pragma giving the distance, keeps II = 1.
- **One reader per m_axi bundle inside DATAFLOW** (HLS 200-1013). Route the other data through the
  reading process and a FIFO.
- **`AGGREGATE compact=bit` is rejected on m_axi ports** (HLS 214-288); structs on m_axi are
  aggregated by default.
- **HLS removes reads whose values are never used.** A bandwidth probe has to fold every word into an
  output; ours writes a per-row checksum.
- **Compile the kernel as plain C++ too.** With a stub for `hls::stream`, the same source runs in a
  laptop testbench in seconds, which caught layout bugs long before a 25-minute build.

## Vitis, XRT and the board

- **Call `setArg` before mapping a buffer.** Otherwise XRT guesses the memory bank; with ports on
  HP0 + HP2 it failed with "Cannot allocate buffer at unknown memory index".
- **Platform timing can fail outside your kernel.** A 0.007 ns miss in the platform's AXI-Lite clock
  crossing stopped one link; rerunning with the `Performance_ExplorePostRoutePhysOpt` implementation
  strategy passed.
- **A link-only change may not reach the package.** After changing only the link configuration (for
  example the clock), the IDE's package step kept the old xclbin; touch `package.cfg` to force it.
- **The IDE compiles the host at `-O0`.** An ARM baseline built that way was 16x too slow; we force
  `-O3` on the reference code with `#pragma GCC optimize`.
- **Kernel launches are not free.** One call costs 0.24–0.38 ms of overhead on this board, so the
  kernel repeats the inference 100 times per call.
- **The board has no battery-backed clock.** It boots in 2022; set the date before a run or every log
  name and CSV timestamp is wrong (some of ours are, see `data/README.md`).
