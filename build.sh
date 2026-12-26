#!/bin/bash
# Build mlbench against the installed DPDK (pkg-config libdpdk, with the cnxk ML driver). On the board: ./build.sh
# Tested to compile against DPDK 24.11 API and 26.11; other install: PKG_CONFIG_PATH=<prefix>/lib/<arch>/pkgconfig ./build.sh
set -e
cc ${CFLAGS:--O3 -march=native -Wall -Wextra} -DALLOW_EXPERIMENTAL_API $(pkg-config --cflags libdpdk) mlbench.c -o mlbench \
   $(pkg-config --libs libdpdk) -lm
echo "built ./mlbench"
