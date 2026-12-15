#!/bin/sh
# Build one design point from the command line (no Vitis IDE):
# HLS synthesis -> kernel .xo -> link (Vivado) -> host -> package.
# Same commands the Vitis 2023.2 IDE runs (taken from the IDE's generated build.make files).
#
#   sh build_point.sh <tag> <kernel.cpp> "<cflags>" <ports> [clock_id=1] [stage=all]
#   e.g. sh build_point.sh p8n1_rd krnl_rd.cpp "-DPREC_BITS=8 -DNPORTS=1 -DPORT_BYTES=16 -DRD_ONLY=1" HP0
#        sh build_point.sh p8n2 krnl_fc.cpp "-DPREC_BITS=8 -DNPORTS=2 -DPORT_BYTES=16" HP0,HP2
#
# ports: one DRAM port per kernel bundle gmem0, gmem1, ..., comma separated.
# clock_id: platform clock, 0 = 150 MHz, 1 = 300, 2 = 75, 3 = 100, 4 = 200, 5 = 400, 6 = 600
#           (data/platform/platforminfo_u96v2.txt; the platform has fixed clocks only).
# stage: all, or hls (C synthesis only, to check timing before a long build).
#
# Environment. Site-specific values can go in scripts/site.env (not tracked; see
# scripts/site.env.example), which this script sources first.
#   XILINX_ROOT    required: folder holding Vitis/2023.2, Vitis_HLS/2023.2 and platforms/2023.2
#   PLATFORM_XPFM  the u96v2_sbc_base_2023_2 .xpfm (default: under $XILINX_ROOT/Vitis/2023.2/base_platforms)
#   PLATFORM_SW    the platform's sw folder: Image, rootfs.ext4, sysroots
#                  (default: $XILINX_ROOT/platforms/2023.2/u96v2_sbc_base_2023_2/sw)
#   BUILD_ROOT     where build folders go, ideally on local disk (default: $HOME/fc_builds)
#   FC_SRC         the kernel and host sources (default: hw/ next to this script)
#   LM_LICENSE_FILE   the Xilinx license, if the install needs one
#
# Output: $BUILD_ROOT/<tag>/sd/{BOOT.BIN, fc.xclbin, fc_host} and reports under link/.
# Several points can build at the same time, each in its own folder (about 25 min each).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/site.env" ] && . "$HERE/site.env"
TAG=${1:?tag}; KRNL=${2:?kernel source}; CFLAGS=${3:?cflags}; PORTS=${4:?ports}
CLKID=${5:-1}; STAGE=${6:-all}
ROOT=${BUILD_ROOT:-$HOME/fc_builds}
SRC=${FC_SRC:-$(cd "$HERE/../hw" && pwd)}
OUT=$ROOT/$TAG
XV=${XILINX_ROOT:?set XILINX_ROOT, see the header of this script}
PLAT=${PLATFORM_XPFM:-$XV/Vitis/2023.2/base_platforms/u96v2_sbc_base_2023_2/export/u96v2_sbc_base_2023_2-vitis-platform/u96v2_sbc_base_2023_2-vitis-platform.xpfm}
SW=${PLATFORM_SW:-$XV/platforms/2023.2/u96v2_sbc_base_2023_2/sw}
SYSROOT=$SW/sysroots/cortexa72-cortexa53-xilinx-linux
CXX=$XV/Vitis/2023.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++

. $XV/Vitis/2023.2/settings64.sh
export PLATFORM_REPO_PATHS=${PLATFORM_REPO_PATHS:-$XV/platforms/2023.2}

mkdir -p $OUT/hls $OUT/link $OUT/host $OUT/package $OUT/sd
step() { echo "[$(date +%H:%M:%S)] $TAG: $*"; }

# ---- 1. HLS ------------------------------------------------------------------
cd $OUT/hls
cat > hls_config.cfg <<EOF
part=xczu3eg-sbva484-1-i

[hls]
flow_target=vitis
package.output.format=xo
package.output.syn=false
syn.file=$SRC/$KRNL
syn.cflags=$CFLAGS
syn.top=krnl_fc
clock=3.3ns
clock_uncertainty=27%
EOF
step "C synthesis"
v++ -c --mode hls --config hls_config.cfg --work_dir krnl_fc > hls.log 2>&1 || { step "HLS FAILED, see $OUT/hls/hls.log"; exit 1; }
grep -h "HLS 200-1016\|HLS 200-789\|Estimated Fmax" hls.log | sed 's/^/    /'
[ "$STAGE" = hls ] && { step "hls stage done"; exit 0; }
step "export .xo"
vitis-run --mode hls --package --config hls_config.cfg --work_dir krnl_fc > package_xo.log 2>&1
[ -f krnl_fc/krnl_fc.xo ] || { step "XO EXPORT FAILED, see $OUT/hls/package_xo.log"; exit 1; }

# ---- 2. host (same flags as the IDE's fc_host component) -----------------------
cd $OUT/host
step "host"
$CXX --sysroot=$SYSROOT -DVITIS_MAJOR_VERSION=2023 -DVITIS_MINOR_VERSION=2 -DVITIS_VERSION=2023.2 -D__USE_XOPEN2K8 \
    -I$SYSROOT/usr/include -I$SYSROOT/usr/include/xrt -I$XV/Vitis_HLS/2023.2/include \
    -g -Wall -Wextra -O0 -g3 -std=c++14 $CFLAGS \
    $SRC/fc_ref.cpp $SRC/fc_host.cpp -o fc_host \
    -L$SYSROOT/usr/lib -lxilinxopencl -lpthread -lrt -lstdc++ -lxrt_coreutil > host.log 2>&1 \
    || { step "HOST FAILED, see $OUT/host/host.log"; exit 1; }

# ---- 3. link -------------------------------------------------------------------
cd $OUT/link
{
    printf 'debug=1\nsave-temps=1\ntemp_dir=fc\nreport_dir=fc/reports\nlog_dir=fc/logs\n\n[advanced]\nmisc=solution_name=fc\n\n[connectivity]\n'
    i=0
    for p in $(echo "$PORTS" | tr ',' ' '); do
        echo "sp=krnl_fc_1.m_axi_gmem$i:$p"
        # 32-bit ports: the y outputs have their own bundle gmemy<i> on the same DRAM port
        case "$CFLAGS" in *PORT_BYTES=4*) echo "sp=krnl_fc_1.m_axi_gmemy$i:$p";; esac
        i=$((i+1))
    done
    printf 'nk=krnl_fc:1:krnl_fc_1\n[clock]\nid=%s:krnl_fc_1\n' "$CLKID"
    # Optional Vivado implementation strategy, for a rerun after a near miss in routed timing,
    # e.g. VIVADO_STRATEGY=Performance_ExplorePostRoutePhysOpt sh build_point.sh ...
    [ -z "${VIVADO_STRATEGY:-}" ] || printf '[vivado]\nprop=run.impl_1.strategy=%s\n' "$VIVADO_STRATEGY"
} > fc-link.cfg
step "link (Vivado, the long step)"
v++ --platform $PLAT --target hw --link $OUT/hls/krnl_fc/krnl_fc.xo --config fc-link.cfg -o fc.xclbin > link.log 2>&1 \
    || { step "LINK FAILED (timing or other), see $OUT/link/link.log"; grep -h "ERROR\|did not meet timing" link.log | head -5; exit 1; }

# ---- 4. package ----------------------------------------------------------------
cd $OUT/package
printf 'temp_dir=package.build\nsave-temps=1\n\n[package]\nout_dir=./package\nkernel_image=%s/Image\nrootfs=%s/rootfs.ext4\n' $SW $SW > package.cfg
step "package"
v++ --platform $PLAT --target hw --package --config package.cfg --package.sd_file $OUT/host/fc_host $OUT/link/fc.xclbin -o fc.xclbin > package.log 2>&1 \
    || { step "PACKAGE FAILED, see $OUT/package/package.log"; exit 1; }
cp package/sd_card/BOOT.BIN package/sd_card/fc.xclbin package/sd_card/fc_host $OUT/sd/
rm -f package/sd_card.img          # 3.7 GB, not needed for reruns
cd $OUT/sd && md5sum BOOT.BIN fc.xclbin fc_host > md5.txt
step "DONE"; cat md5.txt
grep -h "WNS\|TNS" $OUT/link/fc/reports/link/imp/*timing_summary*routed*.rpt 2>/dev/null | head -3
