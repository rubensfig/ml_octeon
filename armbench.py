"""Track A, A3: the same models on the ARM cores (the cost of not offloading).

Runs each ONNX model with ONNX Runtime on the CPU, one thread per process, on 1..P cores in parallel, with the
same input samples as mlbench. Reports inferences/s and ARM cycles per inference (CPU time x core frequency).

usage: python3 armbench.py [--models 'onnx/*.onnx'] [--cores 1 2 4] [--secs 3] [--ghz auto] [--csv results/arm.csv]
       --qdq: use int8 QDQ models from onnx_qdq/ (make_qdq.py) instead of fp32
needs: numpy, onnxruntime (pip install onnxruntime; aarch64 wheels exist)
Note: ONNX Runtime includes a per-call framework cost (a few us). That is a fair "software inference" cost, but a
hand-written NEON kernel could be cheaper for the smallest models; keep that in mind near the crossover.
"""
import argparse, csv, glob, multiprocessing as mp, os, re, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--models", default=str(HERE / "onnx" / "*.onnx"))
ap.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4])
ap.add_argument("--secs", type=float, default=3.0)
ap.add_argument("--ghz", default="auto")
ap.add_argument("--csv", default=str(HERE / "results" / "arm.csv"))
ap.add_argument("--qdq", action="store_true")
A = ap.parse_args()
if A.qdq:
    A.models = A.models.replace("/onnx/", "/onnx_qdq/")


def core_ghz():
    if A.ghz != "auto":
        return float(A.ghz)
    for f in ("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_cur_freq", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
              "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"):
        try:
            return int(open(f).read()) / 1e6
        except OSError:
            pass
    raise SystemExit("core frequency unknown: pass --ghz")


def models_meta():
    with open(HERE / "models.csv") as fh:
        return {r["model"]: r for r in csv.DictReader(fh)}


def worker(path, inp, sample_shape, batch, secs, core, q):
    try:
        os.sched_setaffinity(0, {core})
    except (AttributeError, OSError):
        pass
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    X = np.fromfile(inp, dtype=np.float32).reshape(-1, *sample_shape)
    nb = len(X) // batch; batches = [np.ascontiguousarray(X[i * batch:(i + 1) * batch]) for i in range(min(nb, 64))]
    name = s.get_inputs()[0].name
    for b in batches[:8]:
        s.run(None, {name: b})                      # warm-up
    n, i = 0, 0; lat = []
    c0, w0 = time.process_time(), time.perf_counter()
    while time.perf_counter() - w0 < secs:
        t = time.perf_counter(); s.run(None, {name: batches[i % len(batches)]}); lat.append(time.perf_counter() - t)
        n += 1; i += 1
    q.put((n * batch, time.process_time() - c0, time.perf_counter() - w0, lat))


def main():
    meta = models_meta(); ghz = core_ghz(); ncpu = os.cpu_count()
    Path(A.csv).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(A.csv).exists()
    fh = open(A.csv, "a", newline=""); wr = csv.writer(fh)
    if new:
        wr.writerow(["model", "precision", "batch", "cores", "inferences", "wall_s", "inf_per_s", "inf_per_s_per_core",
                     "arm_cyc_inf", "lat_p50_us", "lat_p99_us", "ghz"])
    for path in sorted(glob.glob(A.models)):
        m = Path(path).stem; r = meta.get(m)
        if r is None:
            continue
        import onnx
        shp = [d.dim_value for d in onnx.load(path).graph.input[0].type.tensor_type.shape.dim]
        b, sample_shape = shp[0], shp[1:]
        for P in A.cores:
            if P > ncpu:
                continue
            q = mp.Queue()
            ps = [mp.Process(target=worker, args=(path, str(HERE / "inputs" / r["input"]), sample_shape, b, A.secs, c % ncpu, q))
                  for c in range(P)]
            for p in ps: p.start()
            res = [q.get() for _ in ps]
            for p in ps: p.join()
            inf = sum(x[0] for x in res); cpu = sum(x[1] for x in res); wall = max(x[2] for x in res)
            lat = np.concatenate([np.array(x[3]) for x in res]) * 1e6
            row = [m, "int8-qdq" if A.qdq else "fp32", b, P, inf, round(wall, 4), round(inf / wall, 1), round(inf / wall / P, 1),
                   round(cpu * ghz * 1e9 / inf, 1), round(float(np.percentile(lat, 50)), 2), round(float(np.percentile(lat, 99)), 2), ghz]
            wr.writerow(row); fh.flush()
            print(*row)
    fh.close()


if __name__ == "__main__":
    main()
