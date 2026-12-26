# Track A: when is it worth offloading inference to the ML engine?

    saved cycles per inference = ARM cycles per inference (A3) - host cycles per inference on the engine path (A2)
    offload worth it <=> saved > 0 and engine rate >= offered load (A1) and latency within the deadline (A5)

| File | Step | Runs on |
|---|---|---|
| `gen_sweep.py` | models (Lucid size sweep n x k, MLP widths, 1D-CNN), batches 1/2/4/8 (the compiler takes batch_size <= 8 and needs tiles >= batch: one sample per tile), inputs from a built-in traffic generator, fp32 references; self-contained | x86 host (torch, onnx, onnxruntime) |
| `docker/Dockerfile` | the `mrvl-tvm` image: Marvell TVM fork + MMLC compiler (self-contained, from ~/code/octeon_ml) | x86 host, `docker build -t mrvl-tvm docker/` |
| `compile_models.sh`, `make_qdq.py`, `summarize_build.py` | compile every ONNX for MLIP (fp16/int8, 1/8 tiles), from `lucid_batch/` | x86 host, `mrvl-tvm` container |
| `mlbench.c`, `build.sh` | A1 engine throughput (`--mode engine --depth D`), A2 host-cost breakdown (`--mode full`), A5 offered load (`--mode load --rate R --timeout-us T`) on rte_mldev, one pinned core | board (DPDK with cnxk ML) |
| `armbench.py` | A3 same models on 1/2/4 ARM cores (ONNX Runtime, one thread per core), cycles per inference | board |
| `run_board.sh` | runs all of the above per compiled model, then `analyze.py` | board |
| `analyze.py` | offload map (`results/offload_map.csv`) and two plots: saved cycles vs model size, throughput vs model size | anywhere |

## Steps
0. After cloning: `chmod +x *.sh` if the scripts are not executable.
1. x86 host, in this folder (`onnx/`, `inputs/`, `ref/`, `build/` are generated, not in git):

       python3 gen_sweep.py                 # 100 ONNX models, ~5 s; --quick for a small first set
       python3 make_qdq.py onnx/*.onnx      # int8 QDQ models (host venv has onnxruntime); skip for fp16 only
       docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work mrvl-tvm ./compile_models.sh
           # TVM exists only inside the mrvl-tvm container; build it once: docker build -t mrvl-tvm docker/
           # narrow with -e PRECS=fp16 -e TILES=8 -e MODELS="lucid_n10_k64_b01 lucid_n10_k64_b08"
2. copy the folder (with `build/`, `inputs/`, `ref/`, `onnx/`, `models.csv`) to the board, then:

       ./build.sh                            # needs DPDK (pkg-config libdpdk) with the cnxk ML driver
       ML_BDF=0000:00:10.0 LCORE=2 ./run_board.sh
3. read `results/offload_map.csv`; plots in `results/`.

## First board run: check these before the sweep
- `mlbench` prints the model's I/O info at start. For a model compiled with batch b, the input should show the
  batch in its first dimension and `elems` = b x sample size. If `elems` is one sample only, tell me: the batch
  handling (`nb_batches`, buffer sizes) needs a change for this driver.
- `max_abs_err` in the CSV compares the first batch with the fp32 reference: expect ~1e-3 (fp16), larger for int8.
- ML engine options from BOARD_FACTS (`hw_queue_lock=1`, OCM page size) go into `ML_DEVARGS=",hw_queue_lock=1,..."`.

## Status (26 Dec 2026)
- gen_sweep.py ran here (100 models, references checked against PyTorch); armbench.py and analyze.py tested on a
  few models (x86, script check only).
- mlbench.c compiles cleanly (`-Wall -Wextra`) against DPDK 26.11 (latest release, 26 Nov 2026) and 23.11; the
  board's tree is 24.11. `rte_mldev.h` is identical between 24.11 and 26.11 apart from comments, so the same code
  runs on either. Build against a specific install with `PKG_CONFIG_PATH=<prefix>/lib/<arch>/pkgconfig ./build.sh`.
  Not yet run on the ML engine.
- Not yet covered: A6 (two models resident, several queue pairs) and a hand-written NEON baseline for the smallest
  models (ONNX Runtime carries a few us of framework cost per call).
