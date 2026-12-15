#!/bin/sh
# run_point.sh: measure one design point on the Ultra96 board, five runs by default,
# and append the results to CSV files.
#
# Run on the board from the SD-card folder that holds fc_host, fc.xclbin and vectors/:
#   cd /run/media/mmcblk0p1
#   sh run_point.sh <label> <clock_MHz> [runs=5] [arm_threads=4] [arm_concurrent=0]
#   e.g. sh run_point.sh p8n1_hp0_300 300
#
# Writes (all under logs/ next to this script's working folder):
#   logs/<label>_<timestamp>_r<k>.log   full fc_host output of each run
#   logs/results_runs.csv               one row per run
#   logs/results.csv                    one row per point: median of the run medians, min to max
#
# arm_concurrent=1 makes fc_host run a second phase with arm_threads ARM reader threads
# reading while the kernel runs. The normal rows in results_runs.csv / results.csv are still the
# kernel-alone phase, unchanged; the contended numbers go to logs/results_concurrent.csv, one row
# per run (kernel B/s, ARM B/s and their sum, each with the matching alone value).
#
# What one run is: fc_host times 20 kernel calls of 100 inferences each and prints their
# median (hw/fc_host.cpp). The point's number is the median of the runs' medians.
#
# Kernel clock: the clock comes from the fabric's clock wizard, which Linux cannot see
# (clk_summary lists only pl0_ref = 100 MHz), so the clock is the value passed in, tied to
# the build by the xclbin md5 (compare with md5sum of fc.xclbin on the build machine).
# Port limit is computed here as NPORTS x PORT_BYTES x clock, because fc_host's own
# "% of port limit" line assumes 150 MHz.
# POSIX sh + busybox tools only (the board image has no python).
# The board has no battery clock and boots in 2022, so set the date first from your computer:
#   ssh root@192.168.2.1 "date -s '$(date '+%Y-%m-%d %H:%M:%S')'"
# Median with an even number of passing runs: the lower of the two middle values.

set -u
LABEL=${1:?usage: sh run_point.sh <label> <clock_MHz> [runs] [arm_threads]}
CLK=${2:?usage: sh run_point.sh <label> <clock_MHz> [runs] [arm_threads]}
RUNS=${3:-5}
THR=${4:-4}
CONC=${5:-0}
N=4096; NITER=100; NCALLS=20
PEAK=4.264e9    # LPDDR4 raw bus rate, 32 pins x 1066 Mb/s (HW User Guide 5.2)

for f in fc_host fc.xclbin vectors/4096/meta.json; do
    [ -e "$f" ] || { echo "missing $f (run from the folder that holds fc_host, fc.xclbin, vectors/)"; exit 1; }
done
mkdir -p logs
TS=$(date +%Y%m%d_%H%M%S)
MD5=$(md5sum fc.xclbin | cut -c1-32)
# rate = first field >= 1000 after the name (the enable/prepare counts before it are small;
# the 11/19 run read 0 with a fixed column index, since the column count differs by kernel version)
PL0=$(awk '$1=="pl0_ref"{for(i=2;i<=NF;i++) if($i+0>=1000){print $i; exit}}' /sys/kernel/debug/clk/clk_summary 2>/dev/null)
[ -n "$PL0" ] || PL0=NA
RUNCSV=logs/results_runs.csv
CONCCSV=logs/results_concurrent.csv
[ "$CONC" = 0 ] || [ -f "$CONCCSV" ] || echo "timestamp,label,clock_mhz,xclbin_md5,run,arm_threads,kernel_median_ms,kernel_Bps,arm_Bps,sum_Bps,sum_min_Bps,sum_max_Bps,kernel_alone_Bps,arm_alone_Bps" > "$CONCCSV"
PTCSV=logs/results.csv
[ -f "$RUNCSV" ] || echo "timestamp,label,prec,nports,port_bytes,clock_mhz,xclbin_md5,run,median_ms,min_ms,max_ms,single_ms,bytes_per_inf,bw_Bps,pct_of_peak,pct_of_port,arm_threads,arm_ms,mismatches,result,load1,pl0_ref_hz" > "$RUNCSV"
[ -f "$PTCSV" ] || echo "timestamp,label,prec,nports,port_bytes,clock_mhz,xclbin_md5,runs,passed,median_ms,min_ms,max_ms,bytes_per_inf,bw_Bps_median,bw_Bps_min,bw_Bps_max,pct_of_peak,pct_of_port,arm_threads,arm_ms_median,load1_start" > "$PTCSV"

LOAD0=$(cut -d' ' -f1 /proc/loadavg)
echo "point $LABEL, clock $CLK MHz, xclbin md5 $MD5, $RUNS runs, ARM $THR threads, concurrent $CONC, load $LOAD0"
MEDS=""; ARMS=""; PASS=0
k=1
while [ "$k" -le "$RUNS" ]; do
    LOG=logs/${LABEL}_${TS}_r${k}.log
    ./fc_host fc.xclbin vectors/4096 $N $NITER $NCALLS "$THR" "$CONC" > "$LOG" 2>&1
    LOAD=$(cut -d' ' -f1 /proc/loadavg)
    ROW=$(awk -v clk="$CLK" -v peak="$PEAK" '
        /^INFO: .*NPORTS=/ { split($2, a, ","); prec=a[1]   # skips the second INFO line of the read-only probe
                             for (i=1;i<=NF;i++) { if ($i ~ /^NPORTS=/) { split($i,b,/[=,]/); np=b[2] }
                                                   if ($i ~ /^PORT_BYTES=/) { split($i,b,/[=,]/); pb=b[2] } } }
        /^latency per inference/ { med=$5; mn=$8; gsub(/[(,]/,"",mn); mx=$10; gsub(/[)]/,"",mx) }
        /^single-inference call/ { single=$3 }
        /^weight bytes per inf/  { bytes=$5 }
        /^ARM baseline/          { arm=$5 }
        /^check vs C\+\+ reference/ { bad=$5 }
        /^TEST /                 { res=$2 }
        END {
            if (med=="" || bytes=="") { print "PARSE_FAIL"; exit }
            bw = bytes / (med * 1e-3); port = np * pb * clk * 1e6
            printf "%s,%s,%s,%s,%s,%s,%s,%s,%.6e,%.2f,%.2f,%s,%s,%s", prec, np, pb, med, mn, mx, single, bytes, bw, 100*bw/peak, 100*bw/port, arm, (bad==""?"NA":bad), (res==""?"NO_RESULT":res)
        }' "$LOG")
    if [ "$ROW" = PARSE_FAIL ]; then
        echo "run $k: could not read fc_host output, see $LOG"; tail -5 "$LOG"
        RES=NO_RESULT
    else
        # ROW fields: prec,np,pb,med,min,max,single,bytes,bw,pctpeak,pctport,arm,bad,result
        set -- $(echo "$ROW" | tr ',' ' ')
        PREC=$1; NP=$2; PB=$3; MED=$4; BYTES=$8; ARM=${12}; RES=${14}
        echo "$(date +%Y-%m-%dT%H:%M:%S),$LABEL,$1,$2,$3,$CLK,$MD5,$k,$4,$5,$6,$7,$8,$9,${10},${11},$THR,${12},${13},${14},$LOAD,$PL0" >> "$RUNCSV"
        echo "run $k: median $MED ms, ARM $ARM ms, $RES"
        if [ "$CONC" != 0 ]; then
            # lines: "concurrent (T ARM thr)  kernel median X ms/inf (Y B/s), ARM Z B/s, kernel + ARM W B/s"
            #        "concurrent range        kernel A to B ms/inf, sum C to D B/s"
            #        "alone for comparison    kernel E B/s, ARM (T thr) F B/s"
            CROW=$(awk '
                /^concurrent \(/       { x=$7; y=$9; gsub(/[(,]/,"",y); z=$12; gsub(/,/,"",z); w=$17 }
                /^concurrent range/    { c=$9; d=$11 }
                /^alone for comparison/ { e=$5; gsub(/,/,"",e); f=$10 }
                END { if (x=="" || c=="" || e=="") { print "NA"; exit }
                      printf "%s,%s,%s,%s,%s,%s,%s,%s", x, y, z, w, c, d, e, f }' "$LOG")
            echo "$(date +%Y-%m-%dT%H:%M:%S),$LABEL,$CLK,$MD5,$k,$THR,$CROW" >> "$CONCCSV"
            echo "  concurrent: $CROW  (kernel ms, kernel B/s, ARM B/s, sum B/s, sum min, sum max, kernel alone, ARM alone)"
        fi
        if [ "$RES" = PASSED ]; then PASS=$((PASS+1)); MEDS="$MEDS $MED"; ARMS="$ARMS $ARM"; fi
    fi
    k=$((k+1))
done

if [ "$PASS" -eq 0 ]; then
    echo "no passing run; nothing added to $PTCSV"; exit 1
fi
# median and range over the passing runs only (a failed check means the timing is not used)
STATS=$(echo $MEDS | tr ' ' '\n' | sort -n | awk '{v[NR]=$1} END {print v[int((NR+1)/2)], v[1], v[NR]}')
ARMMED=$(echo $ARMS | tr ' ' '\n' | sort -n | awk '{v[NR]=$1} END {print v[int((NR+1)/2)]}')
set -- $STATS
LINE=$(awk -v med="$1" -v mn="$2" -v mx="$3" -v bytes="$BYTES" -v np="$NP" -v pb="$PB" -v clk="$CLK" -v peak="$PEAK" 'BEGIN {
    bw=bytes/(med*1e-3); port=np*pb*clk*1e6
    printf "%s,%s,%s,%.6e,%.6e,%.6e,%.2f,%.2f", med, mn, mx, bw, bytes/(mx*1e-3), bytes/(mn*1e-3), 100*bw/peak, 100*bw/port }')
echo "$(date +%Y-%m-%dT%H:%M:%S),$LABEL,$PREC,$NP,$PB,$CLK,$MD5,$RUNS,$PASS,$(echo "$LINE" | cut -d, -f1-3),$BYTES,$(echo "$LINE" | cut -d, -f4-8),$THR,$ARMMED,$LOAD0" >> "$PTCSV"
echo "point $LABEL: $PASS of $RUNS passed; median $1 ms (min $2, max $3); $(echo "$LINE" | cut -d, -f4) B/s = $(echo "$LINE" | cut -d, -f7)% of peak, $(echo "$LINE" | cut -d, -f8)% of port; ARM median $ARMMED ms"
[ "$PASS" -eq "$RUNS" ] || exit 2
