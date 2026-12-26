#!/bin/bash
# Track A on the board: mlbench (engine side) for every compiled model, neonbench (ARM side, C/NEON) for every
# model, optionally armbench (ARM side, ONNX Runtime), then analyze.
#
#   on the x86 host:  python3 gen_sweep.py && python3 make_qdq.py
#                     docker run ... mrvl-tvm ./compile_models.sh       (models, see README)
#                     docker run ... tracka-cross ./cross_build.sh      (bin/arm64/, see README)
#   copy this folder to the board, then on the board:  sudo ./run_board.sh
#   (binaries: bin/arm64/ from cross_build.sh; without it, ./build.sh on the board builds ./mlbench)
#
# Knobs (environment): ML_BDF (ML engine PCI address, BOARD_FACTS: 0000:00:10.0), ML_DEVARGS (e.g. ",hw_queue_lock=1"),
# LCORE (pinned core), GHZ (core clock; default from cpufreq), OPS, DEPTHS, LOAD_MODELS (models for the A5 load
# sweep), RATES, TIMEOUTS, NEON_SECS, SKIP_ENGINE=1, SKIP_NEON=1, ONLY_MISSING=1 (run only builds/models not yet in
# results/engine.csv or results/neon.csv, e.g. after an interrupted sweep), ORT=1 (also run armbench with ONNX Runtime;
# needs python3 with onnxruntime and numpy on the board).
set -u
ML_BDF=${ML_BDF:-0000:00:10.0}; ML_DEVARGS=${ML_DEVARGS:-}; LCORE=${LCORE:-2}
OPS=${OPS:-20000}; DEPTHS=${DEPTHS:-"1 8 32"}
LOAD_MODELS=${LOAD_MODELS:-"lucid_n10_k64 mlp32 cnn1d"}; RATES=${RATES:-"1000 4000 8000 16000 32000"}; TIMEOUTS=${TIMEOUTS:-"100 1000"}
GHZ=${GHZ:-}; NEON_SECS=${NEON_SECS:-2}; G=${GHZ:+--ghz $GHZ}
MLBENCH=${MLBENCH:-}; [ -n "$MLBENCH" ] || { MLBENCH=./mlbench; [ -x bin/arm64/mlbench ] && MLBENCH=bin/arm64/mlbench; }
NEONBENCH=${NEONBENCH:-}; [ -n "$NEONBENCH" ] || { NEONBENCH=bin/arm64/neonbench; [ -x "$NEONBENCH" ] || NEONBENCH=./neonbench; }
EAL="-l $LCORE -a ${ML_BDF}${ML_DEVARGS} --log-level=lib.eal:error"
mkdir -p results; OUT=results/engine.csv
lookup() { awk -F, -v m="$1" -v c="$2" 'NR==1{for(i=1;i<=NF;i++)h[$i]=i;next} $h["model"]==m{print $h[c]}' models.csv; }

[ "${SKIP_ENGINE:-0}" = 1 ] || for bin in build/*/*.bin; do
  n=$(basename "$bin" .bin)                       # <name>_<prec>_t<tiles>_b<batch>
  # ONLY_MISSING=1: skip builds that already have a full-mode row in results/engine.csv
  [ "${ONLY_MISSING:-0}" = 1 ] && [ -f "$OUT" ] && grep -q "^$n,full," "$OUT" && continue
  base=$(echo "$n" | sed -E 's/_(fp16|int8)_t[0-9]+_b([0-9]+)$//'); b=$(echo "$n" | sed -E 's/.*_b([0-9]+)$/\1/')
  key=${base}_b${b}; inp=inputs/$(lookup "$key" input); ref=ref/${key}.f32
  [ -f "$inp" ] || { echo "skip $n (no input for $key)"; continue; }
  $MLBENCH $EAL -- --model "$bin" --input "$inp" --ref "$ref" --mode full --ops $OPS --label "$n" --csv $OUT $G
  for d in $DEPTHS; do
    $MLBENCH $EAL -- --model "$bin" --input "$inp" --ref "$ref" --mode engine --depth $d --ops $OPS --label "$n" --csv $OUT $G
  done
  for lm in $LOAD_MODELS; do
    [ "$base" = "$lm" ] || continue
    for r in $RATES; do for t in $TIMEOUTS; do
      $MLBENCH $EAL -- --model "$bin" --input "$inp" --mode load --depth 8 --rate $r --timeout-us $t --secs 5 --label "$n" --csv $OUT $G
    done; done
  done
done

# ARM side in C/NEON: every model of models.csv (weights/<name>.f32), pinned to the same core
if [ "${SKIP_NEON:-0}" != 1 ]; then
  [ -x "$NEONBENCH" ] || { echo "no neonbench: run cross_build.sh on the x86 host (or cc -O3 -mcpu=native neonbench.c -o neonbench -lm)"; exit 1; }
  tail -n +2 models.csv | while IFS=, read -r model input family name batch _ _ _ n k w _; do
    [ "${ONLY_MISSING:-0}" = 1 ] && [ -f results/neon.csv ] && grep -q "^$model," results/neon.csv && continue
    case $family in lucid) a="--n $n --k $k";; mlp) a="--w $w";; *) a="";; esac
    $NEONBENCH --family $family $a --weights weights/$name.f32 --input inputs/$input --ref ref/$model.f32 \
      --batch $((10#$batch)) --secs $NEON_SECS --core $LCORE --label $model --csv results/neon.csv $G
  done
fi
if [ "${ORT:-0}" = 1 ]; then
  python3 armbench.py --cores 1 2 4 --secs 3 --csv results/arm.csv ${GHZ:+--ghz $GHZ}
fi
# offload map and figures (need python3 with pandas and matplotlib; else copy results/ to a host and run them there)
python3 analyze.py --load 16000 ${GHZ:+--ghz $GHZ} || echo "analyze.py failed: run it on a host with pandas"
python3 offload_board.py && python3 arm_vs_engine_batch.py || echo "figure scripts need matplotlib: run them on a host"
