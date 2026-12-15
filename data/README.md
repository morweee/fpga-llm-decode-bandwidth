# Data

Raw outputs, unedited. Analysis lives in `../docs/results.md`.

## board/

One folder per board session. `scripts/run_point.sh` writes, for each design point:

- `<label>_<timestamp>_r<k>.log`: the full `fc_host` output of run k.
- `results_runs.csv`: one row per run (median, min, max over its 20 calls, bandwidth, ARM baseline,
  output check, board load, xclbin md5).
- `results.csv`: one row per point (median of the run medians, min to max).
- `results_concurrent.csv`: runs with ARM reader threads alongside the kernel.

| folder | contents |
|---|---|
| `2026-10-25/` | first three bitstreams at 150 MHz (int8, 1 x 128-bit; 2 x 128-bit on HP0 + HP1 and HP0 + HP2), before `run_point.sh` existed; `_t1` / `_t4` is the number of ARM baseline threads |
| `2026-11-19/` | int8 on 1 x 128-bit and 2 x 128-bit at 300 MHz |
| `2026-12-01/` | the rest of the grid, the limit tests, ARM contention, `ddr_clock_check.txt` (memory clock registers) and `session_20261201.txt` |

Notes:

- The board appends to the CSVs on its SD card, so `2026-12-01/results.csv` also repeats the two
  rows from 2026-11-19. `sw/analyze.py` keeps each (label, timestamp) once.
- The board has no battery clock. Runs before its date was set carry 2022 timestamps: the
  `p8n1_hp0_300_20221108_*` logs were taken on 2026-11-19 around 11:35.
- `p8n1_b4_300_20261201_140912` is the first 32-bit port build, which read without bursts (156 ms
  per inference); `_135811` is an empty log from an interrupted run of it. The valid 32-bit point is
  `p8n1_b4_300_20261202_002133`.

## builds/

- `routed/<tag>/`: post-route reports from the link step: kernel utilization
  (`kernel_util_routed.rpt`), full timing summary, and for some builds the system estimate and
  `fc.xclbin.info` (the exact v++ link options).
- `hls/<tag>/`: C synthesis reports (`csynth.rpt`: loop II, latency, resource estimate, interface
  and inferred bursts). `_3p3ns` is the 3.3 ns target used for 300 MHz builds, `_6p6ns` the 150 MHz one.
- `builds.csv`: one row per routed build, written by `sw/collect_builds.py`.

Tags: `p<weight bits>n<ports>_b<port bytes>_<MHz>`; `_rd` is the read-only probe, `_b256o64` the
longer-burst build, `_hp02` / `_hp01` the HP ports of a two-port build, `_noburst` the invalid first
32-bit build, `_failed` the probe's first link that missed timing, `_cnt16` and `_storefix` the
synthesis runs after the counter fixes.

## analysis/

- `grid_vs_model.md`: every point against the model, from `sw/analyze.py`.
- `llama_accuracy.md`: output error of the four formats on a Llama-2-7B matrix, from
  `sw/llama_accuracy.py`.

## platform/

- `platforminfo_u96v2.txt`: `platforminfo` output for the platform: the fixed clock list and the
  128-bit HP and HPC ports. Its "Memory Type ddr4, 8 GB" line is generic platform metadata, not this
  board (2 GB LPDDR4).
