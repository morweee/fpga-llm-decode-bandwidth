#!/bin/sh
# Computer side: run several bitstreams on the board in one go, while joined to the board's WiFi.
# For each bundle folder: copy BOOT.BIN, fc.xclbin, fc_host and run_point.sh to the SD card,
# reboot the board, set its date, run the listed points, then copy logs/ back.
#
# One-time setup so no password is asked: ssh-copy-id root@192.168.2.1   (password root)
#   sh scripts/board_session.sh <logs_dir> <bundle_dir> "<label clock runs threads concurrent>" ... -- <bundle_dir> "..." ...
# Each bundle's points are separated from the next bundle by "--".
set -u
BOARD=root@192.168.2.1
SD=/run/media/mmcblk0p1
SSH="ssh -o ConnectTimeout=5 -o BatchMode=yes"
HERE=$(cd "$(dirname "$0")" && pwd)
LOGS=${1:?logs dir}; shift
mkdir -p "$LOGS"
trap 'echo; echo interrupted; exit 130' INT   # Ctrl-C stops the whole session, not one step
say() { echo "[$(date +%H:%M:%S)] $*"; }

wait_board() {
    n=0
    until $SSH $BOARD true 2>/dev/null; do
        n=$((n+1))
        [ $((n % 6)) -eq 0 ] && say "still waiting for the board; rejoin the Ultra96 WiFi on the Mac"
        [ $n -eq 36 ] && { say "3 minutes: if the Ultra96 WiFi is not in the list, hold SW4 10 s, then press it once"; printf '\a'; }
        sleep 5
    done
}

# Copy any test vector file the board does not have yet (compared by size). Each precision
# needs its own W_<fmt>.bin, raw_<fmt>.bin and rowscale_<fmt>.bin next to the shared files.
sync_vectors() {
    V="$HERE/../vectors/4096"
    [ -d "$V" ] || { say "no vectors/4096 here: run python3 sw/fc_ref.py first"; exit 1; }
    HAVE=$($SSH $BOARD "mkdir -p $SD/vectors/4096; cd $SD/vectors/4096; for f in *; do echo \"\$f \$(stat -c %s \$f)\"; done" 2>/dev/null)
    for f in "$V"/*; do
        b=$(basename "$f"); s=$(wc -c < "$f" | tr -d ' ')
        echo "$HAVE" | grep -qx "$b $s" && continue
        say "copying vectors/4096/$b to the board ($s bytes)"
        scp -O -q "$f" $BOARD:$SD/vectors/4096/ || { say "copy of $b failed (SD card full?)"; exit 1; }
    done
    $SSH $BOARD sync
    say "vectors on the board are complete"
}

FIRST=1
while [ $# -gt 0 ]; do
    DIR=$1; shift
    say "=== bundle $DIR"
    wait_board
    [ $FIRST -eq 1 ] && { sync_vectors; FIRST=0; }
    scp -O -q "$DIR/BOOT.BIN" "$DIR/fc.xclbin" "$DIR/fc_host" "$HERE/run_point.sh" $BOARD:$SD/ || { say "copy failed"; exit 1; }
    WANT=$(md5 -q "$DIR/fc.xclbin")
    GOT=$($SSH $BOARD "sync; md5sum $SD/fc.xclbin | cut -c1-32")
    [ "$WANT" = "$GOT" ] || { say "xclbin md5 mismatch on the SD card ($GOT, expected $WANT)"; exit 1; }
    # Software reboot. It sometimes leaves the board's WiFi off (2026-12-01: 2 of 3 times);
    # wait_board then asks for a manual power-cycle with SW4 after 3 minutes.
    $SSH $BOARD "sync; reboot" 2>/dev/null
    T0=$(date +%s)
    say "board is rebooting: rejoin the Ultra96 WiFi when it reappears (about 1 minute)"
    printf '\a'
    # wait for the board to go away, then for a fresh boot (uptime shorter than the time since
    # the reboot command), so a board that is still shutting down is not mistaken for the new one
    n=0; while $SSH $BOARD true 2>/dev/null && [ $n -lt 30 ]; do n=$((n+1)); sleep 2; done
    while :; do
        wait_board
        UP=$($SSH $BOARD "cut -d. -f1 /proc/uptime" 2>/dev/null)
        [ -n "$UP" ] && [ "$UP" -lt $(( $(date +%s) - T0 + 30 )) ] && break
        say "board is up but was not restarted (uptime ${UP:-?} s): waiting for the reboot"
        sleep 10
    done
    $SSH $BOARD "date -s '$(date '+%Y-%m-%d %H:%M:%S')'" > /dev/null
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do
        say "run_point.sh $1"
        $SSH $BOARD "cd $SD && sh run_point.sh $1" 2>&1 | tee -a "$LOGS/session_$(date +%Y%m%d).txt"
        shift
    done
    [ $# -gt 0 ] && shift          # drop the "--"
    scp -O -q -r "$BOARD:$SD/logs/*" "$LOGS/"
    say "logs copied to $LOGS"
done
say "ALL DONE"
