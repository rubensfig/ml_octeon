# Track A: when is it worth offloading inference to the ML engine?

    saved cycles per inference = ARM cycles per inference (A3) - host cycles per inference on the engine path (A2)
    offload worth it <=> saved > 0 and engine rate >= offered load (A1) and latency within the deadline (A5)

| File | Step | Runs on |
|---|---|---|
| `gen_sweep.py` | models (Lucid size sweep n x k, MLP widths, 1D-CNN), batches 1/2/4/8 (the compiler takes batch_size <= 8 and needs tiles >= batch: one sample per tile), inputs from a built-in traffic generator, fp32 references; self-contained | x86 host (torch, onnx, onnxruntime) |
| `docker/Dockerfile` | the `mrvl-tvm` image: Marvell TVM fork + MMLC compiler (self-contained, from ~/code/octeon_ml) | x86 host, `docker build -t mrvl-tvm docker/` |
| `compile_models.sh`, `make_qdq.py`, `summarize_build.py` | compile every ONNX for MLIP (fp16/int8, 1/8 tiles), from `lucid_batch/` | x86 host, `mrvl-tvm` container |
| `mlbench.c` | A1 engine throughput (`--mode engine --depth D`), A2 host-cost breakdown (`--mode full`), A5 offered load (`--mode load --rate R --timeout-us T`) on rte_mldev, one pinned core; cycles are core cycles (timer ticks x core clock / timer clock) | board |
| `neonbench.c` | A3, the ARM baseline: the same models written in C (NEON intrinsics for dot products, Lucid vectorised over filters), one pinned core, output checked against the ONNX reference | board |
| `docker/cross/Dockerfile`, `cross_build.sh` | cross-build static arm64 binaries on the x86 host: `bin/arm64/{mlbench,neonbench,dpdk-test-mldev}`, DPDK (static, cnxk ML driver) built once into `.cross/` | x86 host, `tracka-cross` container |
| `build.sh` | alternative: build mlbench on the board against an installed DPDK | board |
| `armbench.py` | A3 with ONNX Runtime from Python (optional, `ORT=1`): shows the framework cost next to the C baseline | board (python3, onnxruntime) |
| `run_board.sh` | mlbench per compiled model, neonbench per model, optionally armbench, then `analyze.py` | board |
| `analyze.py` | offload map (`results/offload_map.csv`) and two plots: saved cycles vs model size, throughput vs model size | anywhere |

## Steps
0. After cloning: `chmod +x *.sh` if the scripts are not executable.
1. x86 host, in this folder (`onnx/`, `inputs/`, `ref/`, `weights/`, `build/`, `bin/` are generated, not in git):

       python3 gen_sweep.py                 # 100 ONNX models, ~5 s; --quick for a small first set
       python3 make_qdq.py onnx/*.onnx      # int8 QDQ models (host venv has onnxruntime); skip for fp16 only
       docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work mrvl-tvm ./compile_models.sh
           # TVM exists only inside the mrvl-tvm container; build it once: docker build -t mrvl-tvm docker/
           # narrow with -e PRECS=fp16 -e TILES=8 -e MODELS="lucid_n10_k64_b01 lucid_n10_k64_b08"
2. x86 host, cross-build the board programs (static, nothing to install on the board):

       docker build -t tracka-cross docker/cross/          # once
       docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work tracka-cross ./cross_build.sh
           # first run builds DPDK for arm64 into .cross/ (~5-10 min); then a few seconds
           # DPDK_REF=v24.11 (default, as the board tree) or v26.11; DPDK_SRC=/path to use a local (e.g. Marvell) tree
3. copy the folder (with `bin/`, `build/`, `inputs/`, `ref/`, `weights/`, `models.csv`) to the board, then:

       sudo ML_BDF=0000:00:10.0 LCORE=2 ./run_board.sh      # GHZ=<core clock> if cpufreq is not readable
4. read `results/offload_map.csv`; plots in `results/`.

## First board run: check these before the sweep
- `mlbench` prints the model's I/O info at start. For a model compiled with batch b, the input should show the
  batch in its first dimension and `elems` = b x sample size. If `elems` is one sample only, tell me: the batch
  handling (`nb_batches`, buffer sizes) needs a change for this driver.
- `max_abs_err` in the CSV compares the first batch with the fp32 reference: expect ~1e-3 (fp16), larger for int8.
- `neonbench` prints `err` per model: expect ~1e-7 (fp32 C vs fp32 ONNX); analyze.py warns above 1e-3.
- The core clock: both programs read cpufreq; if the CSV shows `ghz` 0, rerun with `GHZ=<clock>` (cycles are
  then time x clock, the same unit on both sides).
- ML engine options from BOARD_FACTS (`hw_queue_lock=1`, OCM page size) go into `ML_DEVARGS=",hw_queue_lock=1,..."`.

## Status (26 Dec 2026)
- gen_sweep.py: 100 models (batches 1/2/4/8), references checked against PyTorch, weights for neonbench.
- Compile on caswell-s2 (mrvl-tvm): fp16 Lucid, MLP and 1D-CNN compile; Lucid now exports MaxPool instead of
  ReduceMax so it should compile as a single MLIP region (check: `grep -l "multiple regions" build/*/compile.log`).
- cross_build.sh ran here (Ubuntu 24.04, gcc 13 aarch64, DPDK 24.11): static mlbench (cn10k ML driver linked in),
  neonbench, dpdk-test-mldev. neonbench under qemu-aarch64 matches the ONNX references; on x86 it matches for all
  100 models (max error 1e-7). analyze.py checked end to end with placeholder engine rows.
- Not yet run on the board. Not yet covered: A6 (several models / queue pairs; at 8 tiles: one b08 model vs eight
  b01 models side by side).
