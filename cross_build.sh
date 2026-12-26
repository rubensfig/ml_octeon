#!/bin/bash
# Cross-build all Track A board programs for the Octeon (arm64, Neoverse N2) on an x86 host.
# Output, static binaries that need nothing installed on the board:
#   bin/arm64/mlbench          ML engine side (rte_mldev, cnxk ML driver linked in)
#   bin/arm64/neonbench        ARM side, models in C with NEON
#   bin/arm64/dpdk-test-mldev  DPDK's own ML test app, for a cross-check of mlbench
#
# Run inside the cross container (x86 host):
#   docker build -t trackA-cross docker/cross/
#   docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work trackA-cross ./cross_build.sh
# or directly on a host with gcc-aarch64-linux-gnu, meson, ninja and pyelftools.
#
# DPDK: built once into .cross/ (static, only the drivers mlbench needs, ~5-10 min), reused afterwards.
#   DPDK_REF=v24.11 (default: the version of the board tree ~/code/dpdk) or e.g. v26.11, cloned from GitHub,
#   DPDK_SRC=/path/to/dpdk to use a local tree instead (e.g. a Marvell tree), REBUILD_DPDK=1 to rebuild.
# CPU=neoverse-n2 (default) sets -mcpu for both programs.
set -eu
cd "$(dirname "$0")"
DPDK_REF=${DPDK_REF:-v24.11}; CPU=${CPU:-neoverse-n2}; CC=${CROSS_CC:-aarch64-linux-gnu-gcc}
X=$PWD/.cross; OUT=$PWD/bin/arm64
if [ -n "${DPDK_SRC:-}" ]; then PREFIX=$X/dpdk-arm64-local; else PREFIX=$X/dpdk-arm64-${DPDK_REF#v}; fi
command -v $CC >/dev/null || { echo "cross_build.sh: $CC not found (use the trackA-cross container: see the header)"; exit 1; }
mkdir -p "$X" "$OUT"

# ---- DPDK for arm64 (static) ----
if [ ! -f "$PREFIX/.done" ] || [ "${REBUILD_DPDK:-0}" = 1 ]; then
  if [ -n "${DPDK_SRC:-}" ]; then SRC=$DPDK_SRC
  else
    SRC=$X/dpdk-src-$DPDK_REF
    [ -d "$SRC" ] || git clone -q --depth 1 --branch "$DPDK_REF" https://github.com/DPDK/dpdk.git "$SRC"
  fi
  # own cross file: DPDK's arm64_cn10k_linux_gcc wants ccache and aarch64-linux-gnu-pkg-config
  cat > "$X/cross-cn10k.ini" <<EOF
[binaries]
c = '$CC'
cpp = '${CC%gcc}g++'
ar = '${CC%gcc}gcc-ar'
strip = '${CC%gcc}strip'
pkg-config = 'false'
pcap-config = ''

[host_machine]
system = 'linux'
cpu_family = 'aarch64'
cpu = 'armv8.6-a'
endian = 'little'

[properties]
platform = 'cn10k'
EOF
  B=$X/build-$(basename "$PREFIX"); rm -rf "$B"
  meson setup "$B" "$SRC" --cross-file "$X/cross-cn10k.ini" --prefix "$PREFIX" --libdir lib \
    -Ddefault_library=static -Dtests=false -Denable_docs=false -Denable_kmods=false \
    -Denable_apps= \
    -Denable_drivers=bus/pci,bus/vdev,common/cnxk,mempool/cnxk,mempool/ring,ml/cnxk \
    -Denable_libs=mldev,security,cryptodev,ethdev,net,mbuf,hash,meter,rcu,timer,eventdev,dmadev
  ninja -C "$B" install >/dev/null
  echo "$SRC" > "$PREFIX/.src"; touch "$PREFIX/.done"
fi
PC=$PREFIX/lib/pkgconfig
[ -f "$PC/libdpdk.pc" ] || { echo "cross_build.sh: no libdpdk.pc under $PC"; exit 1; }
grep -q "rte_ml_cnxk" "$PC/libdpdk.pc" "$PREFIX"/lib/*.a 2>/dev/null || ls "$PREFIX"/lib/librte_ml_cnxk.a >/dev/null

# ---- programs ----
CFL="-O3 -mcpu=$CPU -Wall -Wextra"
$CC $CFL -DALLOW_EXPERIMENTAL_API $(PKG_CONFIG_LIBDIR=$PC pkg-config --cflags libdpdk) mlbench.c -o "$OUT/mlbench" \
    -static $(PKG_CONFIG_LIBDIR=$PC pkg-config --static --libs libdpdk) -lm
$CC $CFL neonbench.c -o "$OUT/neonbench" -static -lm
# DPDK's own ML test app, linked static like mlbench (meson would link it against this host's glibc)
SRC=$(cat "$PREFIX/.src"); [ -n "${DPDK_SRC:-}" ] && SRC=$DPDK_SRC
if [ -d "$SRC/app/test-mldev" ]; then
  $CC -O2 -mcpu=$CPU -DALLOW_EXPERIMENTAL_API $(PKG_CONFIG_LIBDIR=$PC pkg-config --cflags libdpdk) "$SRC"/app/test-mldev/*.c \
      -o "$OUT/dpdk-test-mldev" -static $(PKG_CONFIG_LIBDIR=$PC pkg-config --static --libs libdpdk) -lm \
      || echo "dpdk-test-mldev not built (optional)"
fi
for f in "$OUT"/*; do printf '%-28s %s\n' "$(basename "$f")" "$(file -b "$f" | cut -d, -f1-2)"; done
echo "copy the trackA folder (with bin/, build/, inputs/, ref/, weights/) to the board and run ./run_board.sh"
