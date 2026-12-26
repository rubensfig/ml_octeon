"""Track A: offload map from board runs of mlbench (results/engine.csv) and neonbench (results/neon.csv).

For each model x batch x tiles, in time per inference (ns; cycles = ns x --ghz):
    saved_async_ns = ARM time - engine host CPU        (worker hands requests over and does other work meanwhile)
    saved_block_ns = ARM time - engine latency / batch (worker waits for each result)
    core_share_*   = saved time x --load               (share of one core that offloading frees)
    cores_to_match = engine inferences/s (32 in flight) / one ARM core's inferences/s
Builds whose engine output differs from the fp32 reference (max error > --max-err) are listed and left out.
Repeated runs of one build are combined by their median.

Output: results/offload_map.csv. Figures: offload_board.py and arm_vs_engine_batch.py (same inputs).
usage:  python3 analyze.py [--load 16000] [--ghz 2.07] [--max-err 0.01]
"""
import argparse, re
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--load", type=float, default=16000.0, help="offered inferences/s (2 x 8k BNG target)")
ap.add_argument("--ghz", type=float, default=0.0, help="core clock, only to add cycle columns (CN106XX: 2.07)")
ap.add_argument("--max-err", type=float, default=1e-2, help="engine builds above this error vs fp32 are left out")
A = ap.parse_args()
R = HERE / "results"
for p in (R / "engine.csv", R / "neon.csv"):
    if not p.exists():
        raise SystemExit(f"need {p} (run run_board.sh on the board)")
meta = pd.read_csv(HERE / "models.csv")
macs = meta.drop_duplicates("name").set_index("name")["macs"]

E = pd.read_csv(R / "engine.csv")
pat = re.compile(r"(?P<name>.+)_(?P<prec>fp16|int8)_t(?P<tiles>\d+)_b(?P<b>\d+)$")
E = pd.concat([E, E["label"].str.extract(pat)], axis=1).dropna(subset=["name"])
E["tiles"] = E["tiles"].astype(int); E["batch"] = E["b"].astype(int)
err = E[E["mode"] == "full"].groupby("label").max_abs_err.max()
bad = err[err > A.max_err]
if len(bad):
    print(f"left out, engine output differs from the fp32 reference (> {A.max_err}):")
    print(bad.round(4).to_string())
E = E[~E.label.isin(bad.index)]
k = ["name", "prec", "tiles", "batch"]
full = E[E["mode"] == "full"].groupby(k, as_index=False).agg(eng_host_ns=("host_ns_inf", "median"), eng_lat_us=("lat_p50_us", "median"),
                                                              eng_lat_p99_us=("lat_p99_us", "median"), eng_err=("max_abs_err", "max"))
sat = E[(E["mode"] == "engine") & (E.depth == 32)].groupby(k, as_index=False).agg(eng_inf_s=("inf_per_s", "median"))

N = pd.read_csv(R / "neon.csv")
bad_arm = N[N.max_abs_err > 1e-3]
if len(bad_arm):
    print("WARNING: neonbench output differs from the ONNX reference:\n", bad_arm[["model", "max_abs_err"]].to_string(index=False))
N["name"] = N.model.str.rsplit("_b", n=1).str[0]
arm = N.groupby(["name", "batch"], as_index=False).agg(arm_ns=("ns_inf", "median"), arm_inf_s=("inf_per_s", "median"))

M = full.merge(sat, on=k, how="left").merge(arm, on=["name", "batch"])
M["family"] = M["name"].str.extract(r"^(lucid|mlp|cnn1d)")[0]; M["macs"] = M["name"].map(macs)
M["saved_async_ns"] = M.arm_ns - M.eng_host_ns
M["saved_block_ns"] = M.arm_ns - M.eng_lat_us * 1e3 / M.batch
M["core_share_async"] = M.saved_async_ns * 1e-9 * A.load
M["core_share_block"] = M.saved_block_ns * 1e-9 * A.load
M["cores_to_match"] = M.eng_inf_s / M.arm_inf_s
M["offload_async"] = M.saved_async_ns > 0
M["offload_block"] = M.saved_block_ns > 0
if A.ghz > 0:
    for c in ("arm_ns", "eng_host_ns", "saved_async_ns", "saved_block_ns"):
        M[c.replace("_ns", "_cyc")] = M[c] * A.ghz
M = M.sort_values(["family", "macs", "batch", "tiles"])
M.to_csv(R / "offload_map.csv", index=False)

pd.set_option("display.width", 200)
T = M[M.tiles == M.batch]
print(f"\nmodels with ARM and engine results: {M.name.nunique()} ({T.groupby('family').name.nunique().to_dict()}), tiles = batch")
print(T.groupby("batch")[["core_share_async", "core_share_block", "cores_to_match"]].median().round(3).rename(
    columns=lambda c: c + " (median)").to_string())
for b, g in T[T.family == "lucid"].groupby("batch"):
    w = g[g.offload_block]
    print(f"Lucid, batch {b}: a waiting worker gains from {int(w.macs.min()) if len(w) else '-'} multiply-adds up; "
          f"largest core share saved at {A.load:g}/s: {g.core_share_async.max():.2f}")
print("wrote", R / "offload_map.csv")
