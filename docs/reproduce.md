# Reproducing the measurements

Three levels, each needing more than the last.

## 1. Laptop only: the kernel's logic

Any machine with g++ or clang++ (macOS, Linux). No Vitis, no board.

```sh
cd hw
make test        # 32 configurations: 4 formats x 1-4 ports x 32/128-bit, n = 512, bit exact
make test-alt    # 24 configurations with rows alternated between ports
make test-rd     # 48 configurations of the read-only probe (row stride, base offset)
make test-conc   # ARM reader threads with a fake kernel
make tb PREC_BITS=4 NPORTS=2 PORT_BYTES=8   # one configuration -> build/tb_p4_n2_b8
```

The 512 x 512 vectors are checked in. For the full 4096 x 4096 layer:

```sh
pip install numpy
python3 sw/fc_ref.py          # writes vectors/512 and vectors/4096 (about 125 MB, not tracked)
cd hw && make test-full       # the four formats at n = 4096
```

The analysis runs on the checked-in board data with the standard library (matplotlib for the chart):

```sh
python3 sw/analyze.py data/board/2026-12-01/results.csv --md table.md --plot chart.png
python3 sw/collect_builds.py  # rebuilds data/builds/builds.csv from the reports
python3 sw/plot_overview.py   # the README chart, docs/figures/latency_vs_port.png
```

## 2. Hardware builds

Needs Linux with Vitis 2023.2 (HLS, Vivado, v++) and the Avnet `u96v2_sbc_base_2023_2` platform.
Copy `scripts/site.env.example` to `scripts/site.env` and set at least `XILINX_ROOT`; see the header
of `scripts/build_point.sh` for the other variables.

```sh
# C synthesis only (about 1 minute): check II and the timing estimate first
sh scripts/build_point.sh p8n1_b8 krnl_fc.cpp "-DPREC_BITS=8 -DNPORTS=1 -DPORT_BYTES=8" HP0 1 hls

# full build (about 25 minutes): synthesis, .xo, link at 300 MHz (clock id 1), host, package
sh scripts/build_point.sh p8n1_b8 krnl_fc.cpp "-DPREC_BITS=8 -DNPORTS=1 -DPORT_BYTES=8" HP0 1
```

Several builds can run at once, each in its own folder under `$BUILD_ROOT`. The script prints the
routed WNS at the end; the board files land in `$BUILD_ROOT/<tag>/sd/`. Configurations used for the
grid:

| tag | `-D` flags | ports |
|---|---|---|
| `p<bits>n1_b4` | `PREC_BITS=<bits> NPORTS=1 PORT_BYTES=4` | `HP0` |
| `p<bits>n1_b8` | `PREC_BITS=<bits> NPORTS=1 PORT_BYTES=8` | `HP0` |
| `p<bits>n1_b16` | `PREC_BITS=<bits> NPORTS=1 PORT_BYTES=16` | `HP0` |
| `p8n2` | `PREC_BITS=8 NPORTS=2 PORT_BYTES=16` | `HP0,HP2` |
| `p8n1_b256o64` | `PREC_BITS=8 NPORTS=1 PORT_BYTES=16 AXI_BURST=256 AXI_OUTSTANDING=64` | `HP0` |
| `p8n1_rd` | `PREC_BITS=8 NPORTS=1 PORT_BYTES=16 RD_ONLY=1`, kernel `krnl_rd.cpp` | `HP0` |

## 3. Board runs

Needs an Ultra96-V2 with an SD card flashed from a build's `sd_card.img` once; after that, each
design needs only `BOOT.BIN`, `fc.xclbin` and `fc_host` copied to the card's boot partition and a
reboot. The board's WiFi access point serves `root@192.168.2.1`.

On the board, from the folder holding those files, `run_point.sh` and `vectors/4096/`:

```sh
date -s '2026-12-01 22:00:00'       # the board has no battery clock
sh run_point.sh p8n1_b8_300 300      # label, clock MHz, [runs=5] [ARM threads=4] [ARM alongside=0]
```

It writes one log per run and appends to `logs/results_runs.csv` and `logs/results.csv`.

To run many bitstreams unattended from a computer on the board's WiFi (macOS, uses `md5 -q`):

```sh
sh scripts/board_session.sh data/board/<date> \
    <build>/sd "p8n1_b8_300 300 5 4 0" -- <other build>/sd "p4n1_b8_300 300 5 4 0"
```

It copies any missing vectors, copies each bundle, checks the xclbin md5 on the card, reboots, sets
the date, runs the listed points and copies the logs back.
