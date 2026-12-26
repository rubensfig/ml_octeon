#!/bin/bash
# Compile every model in onnx/ for the MLIP at several tile counts and precisions.
# Follows the flow in MarvellMLTools/notebooks/Resnet50.ipynb (tvmc, target "mrvl, llvm"),
# run inside the mrvl-tvm container built from ~/code/octeon_ml/Dockerfile:
#
#   cd ~/code/playground/lucid_batch
#   python3 make_qdq.py onnx/*.onnx        # on the host first, for int8 (needs onnxruntime)
#   docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work mrvl-tvm ./compile_models.sh   # all models
#   docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work -e PRECS=fp16 -e TILES=8 \
#       -e MODELS="lucid_n10_k64_b01 lucid_n10_k64_b08" mrvl-tvm ./compile_models.sh
#
# Output per model: build/<name>/<name>.bin (MLIP binary for libmldpc/rte_mldev),
#                   build/<name>/<name>.tar (TVM module), build/<name>/compile.log,
#                   build/<name>/compiler_dir/* when the compiler writes stats (OCM use per tile).
# Names follow the existing ml/models convention: <model>_<prec>_t<tiles>_b<batch>, e.g. lucid_fp16_t08_b16.
set -u
TILES=${TILES:-"1 8"}             # per model only values >= batch are used, and tiles = batch is added
PRECS=${PRECS:-"fp16 int8"}
MODE=${MODE:-hw}                 # hw: board binary; sim: run with tvmc run on mrvl-mlsim
ARCH=${ARCH:-cn10ka}
PIN=${PIN:-0}                    # 1: add -wb_pin_ocm=1 (pinned models failed with -12 when OCM was full, BOARD_FACTS);
                                 # 0: leave the flag out (this compiler rejects -wb_pin_ocm=0)
PINOPT=""; [ "$PIN" = 1 ] && PINOPT=" -wb_pin_ocm=1"

# with docker -u, HOME is often "/" (not writable); TVM's egg install needs a writable home to load
[ -w "${HOME:-/}" ] || export HOME=/tmp
if ! err=$(python3 -c "import tvm" 2>&1); then
  echo "compile_models.sh: 'import tvm' failed in $(command -v python3):"
  echo "$err" | tail -3 | sed 's/^/  /'
  echo "Run it inside the mrvl-tvm container:"
  echo "  docker run --rm -u \$(id -u):\$(id -g) -e HOME=/tmp -v \$PWD:/work -w /work mrvl-tvm ./compile_models.sh"
  echo "  (build the image once with: docker build -t mrvl-tvm docker/)"
  exit 1
fi

if [ ! -d onnx ] || [ -z "$(ls onnx/*.onnx 2>/dev/null)" ]; then
  echo "compile_models.sh: no onnx/ models here. Generate them first on the host: python3 gen_sweep.py"
  exit 1
fi

MODELS=${MODELS:-$(cd onnx && ls *.onnx | sed 's/\.onnx$//')}

export TVM_CONFIGS_JSON_DIR=${TVM_CONFIGS_JSON_DIR:-/opt/mrvl/host/share/tvm/configs}
export MRVL_SAVE_MODEL_BIN=1     # makes the compiler drop the .bin next to the module
export TVM_NUM_THREADS=1
if [ "$MODE" = hw ]; then
  LLVM=(--target-llvm-mtriple=aarch64-linux-gnu --cross-compiler aarch64-linux-gnu-gcc)
else
  LLVM=()                         # sim: host llvm, as in the notebook
fi

case " $PRECS " in *" int8 "*)
  if [ ! -d onnx_qdq ]; then
    python3 -c "import onnxruntime.quantization" 2>/dev/null || {
      echo "int8 needs onnx_qdq/: run 'python3 make_qdq.py onnx/*.onnx' on the host first, or use PRECS=fp16"; exit 1; }
    python3 make_qdq.py onnx/*.onnx
  fi ;;
esac
mkdir -p build; ok=0; bad=0
for m in $MODELS; do
  base=${m%_b*}; b=${m##*_b}
  for p in $PRECS; do
    src=$PWD/onnx/$m.onnx; [ "$p" = int8 ] && src=$PWD/onnx_qdq/$m.onnx
    # mrvl-tmlc maps one sample per tile: it needs tiles >= batch (and batch <= 8).
    # Use the TILES values that are >= batch, plus tiles = batch itself.
    bn=$((10#$b)); tl=""
    for t in $TILES $bn; do [ "$t" -ge "$bn" ] && case " $tl " in *" $t "*) ;; *) tl="$tl $t";; esac; done
    for t in $tl; do
      n=${base}_${p}_t$(printf %02d $t)_b$b; d=build/$n
      rm -rf $d; mkdir -p $d
      ( cd $d && python3 -m tvm.driver.tvmc compile \
          --target="mrvl, llvm" \
          --target-mrvl-num_tiles $t \
          --target-mrvl-mattr "$MODE -arch=$ARCH -quantize=$p$PINOPT" \
          "${LLVM[@]}" --output $n.tar "$src" ) > $d/compile.log 2>&1
      # the .bin lands in bin_tvmgen_mrvl_main_0/ (SDK 25.08) or bin_model_0/ (later SDKs)
      bin=$(find $d -path '*bin_*' -name '*.bin' | head -1)
      if [ -n "$bin" ]; then
        mv "$bin" $d/$n.bin; ok=$((ok+1))
        printf "ok   %-28s %8d B\n" $n $(stat -c %s $d/$n.bin)
      else
        bad=$((bad+1)); echo "FAIL $n  (see $d/compile.log)"
      fi
    done
  done
done
echo "$ok compiled, $bad failed"
python3 summarize_build.py build > build/summary.csv && echo "-> build/summary.csv"
