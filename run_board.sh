#!/bin/bash
# Track A on the board: run mlbench (engine side) for every compiled model, then armbench (ARM side), then analyze.
#
#   on the x86 host:  python3 gen_sweep.py && docker run --rm -v $PWD:/work mrvl-tvm ./compile_models.sh
#   copy this folder (with build/) to the board, then on the board:
#   ./build.sh && ./run_board.sh
#
# Knobs (environment): ML_BDF (ML engine PCI address, BOARD_FACTS: 0000:00:10.0), ML_DEVARGS (e.g. ",hw_queue_lock=1"),
# LCORE (pinned core), OPS, DEPTHS, LOAD_MODELS (models for the A5 load sweep), RATES, TIMEOUTS, SKIP_ARM=1.
set -u
ML_BDF=${ML_BDF:-0000:00:10.0}; ML_DEVARGS=${ML_DEVARGS:-}; LCORE=${LCORE:-2}
OPS=${OPS:-20000}; DEPTHS=${DEPTHS:-"1 8 32"}
LOAD_MODELS=${LOAD_MODELS:-"lucid_n10_k64 mlp32 cnn1d"}; RATES=${RATES:-"1000 4000 8000 16000 32000"}; TIMEOUTS=${TIMEOUTS:-"100 1000"}
EAL="-l $LCORE -a ${ML_BDF}${ML_DEVARGS} --log-level=lib.eal:error"
mkdir -p results; OUT=results/engine.csv
lookup() { awk -F, -v m="$1" -v c="$2" 'NR==1{for(i=1;i<=NF;i++)h[$i]=i;next} $h["model"]==m{print $h[c]}' models.csv; }

for bin in build/*/*.bin; do
  n=$(basename "$bin" .bin)                       # <name>_<prec>_t<tiles>_b<batch>
  base=$(echo "$n" | sed -E 's/_(fp16|int8)_t[0-9]+_b([0-9]+)$//'); b=$(echo "$n" | sed -E 's/.*_b([0-9]+)$/\1/')
  key=${base}_b${b}; inp=inputs/$(lookup "$key" input); ref=ref/${key}.f32
  [ -f "$inp" ] || { echo "skip $n (no input for $key)"; continue; }
  ./mlbench $EAL -- --model "$bin" --input "$inp" --ref "$ref" --mode full --ops $OPS --label "$n" --csv $OUT
  for d in $DEPTHS; do
    ./mlbench $EAL -- --model "$bin" --input "$inp" --ref "$ref" --mode engine --depth $d --ops $OPS --label "$n" --csv $OUT
  done
  for lm in $LOAD_MODELS; do
    [ "$base" = "$lm" ] || continue
    for r in $RATES; do for t in $TIMEOUTS; do
      ./mlbench $EAL -- --model "$bin" --input "$inp" --mode load --depth 8 --rate $r --timeout-us $t --secs 5 --label "$n" --csv $OUT
    done; done
  done
done

if [ "${SKIP_ARM:-0}" != 1 ]; then
  python3 armbench.py --cores 1 2 4 --secs 3 --csv results/arm.csv
fi
python3 analyze.py --load 8000 --deadline-us 1000
