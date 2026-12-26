"""Track A: turn engine (mlbench) and ARM (neonbench, optionally armbench) results into the offload map.

    saved time per inference = ARM time per inference (C/NEON) - host CPU time per inference on the engine path
    offload worth it <=> saved > 0, engine rate >= offered load, latency within the deadline

Inputs:  results/engine.csv (mlbench, mode full; label = build name <model>_<prec>_t<tiles>_b<batch>),
         results/neon.csv (neonbench: the ARM baseline, models in C/NEON on one core),
         results/arm.csv (armbench, ONNX Runtime; optional, shown for comparison), models.csv (gen_sweep)
The comparison is in time per inference (ns), which needs no core clock: mlbench host_ns_inf (CPU time on the
engine path) vs neonbench ns_inf (CPU time of the C model). Cycles are time x clock; with --ghz they are added.
core_share_saved = ARM time saved per inference x offered load: the share of one core that offloading frees.
Outputs: results/offload_map.csv, results/offload_saved_time.png, results/offload_throughput.png
usage:   python3 analyze.py [--deadline-us 1000] [--load 8000]
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--deadline-us", type=float, default=1000.0)
ap.add_argument("--load", type=float, default=8000.0, help="offered inferences/s (BNG target 4-8k)")
ap.add_argument("--ghz", type=float, default=0.0, help="core clock, only to add cycle columns")
A = ap.parse_args()
R = HERE / "results"
meta = pd.read_csv(HERE / "models.csv")

eng_p, neon_p, ort_p = R / "engine.csv", R / "neon.csv", R / "arm.csv"
if not eng_p.exists() or not neon_p.exists():
    raise SystemExit(f"need {eng_p} and {neon_p} (run run_board.sh on the board)")
E = pd.read_csv(eng_p); E = E[E["mode"] == "full"].copy()
pat = re.compile(r"(?P<name>.+)_(?P<prec>fp16|int8)_t(?P<tiles>\d+)_b(?P<b>\d+)$")
parsed = E["label"].str.extract(pat)
E = pd.concat([E, parsed], axis=1).dropna(subset=["name"])
E["model"] = E["name"] + "_b" + E["b"]
E = E.groupby(["model", "prec", "tiles"], as_index=False).agg(
    eng_host_ns_inf=("host_ns_inf", "median"),
    eng_inf_per_s=("inf_per_s", "median"), eng_lat_p99_us=("lat_p99_us", "median"), eng_err=("max_abs_err", "max"))
N = pd.read_csv(neon_p)
bad = N[N.max_abs_err > 1e-3]
if len(bad): print("WARNING: neonbench output differs from the ONNX reference:\n", bad[["model", "max_abs_err"]].to_string(index=False))
Arm1 = N.groupby("model", as_index=False).agg(arm_ns_inf=("ns_inf", "median"), arm_inf_per_s_core=("inf_per_s", "median"),
                                              arm_lat_p99_us=("lat_p99_us", "median"))
if ort_p.exists():
    O = pd.read_csv(ort_p)
    O = O.assign(ort_ns_inf=1e9 / O.inf_per_s_per_core)
    Arm1 = Arm1.merge(O[O.cores == 1].groupby("model", as_index=False).agg(ort_ns_inf=("ort_ns_inf", "median")), on="model", how="left")
M = E.merge(Arm1, on="model").merge(meta[["model", "name", "family", "batch", "macs", "params"]], on="model")
M["saved_ns_inf"] = M["arm_ns_inf"] - M["eng_host_ns_inf"]
M["core_share_saved"] = M["saved_ns_inf"] * 1e-9 * A.load
if A.ghz > 0:
    for c in ("arm_ns_inf", "eng_host_ns_inf", "saved_ns_inf"): M[c.replace("_ns_", "_cyc_")] = M[c] * A.ghz
M["arm_cores_needed"] = A.load / M["arm_inf_per_s_core"]
M["engine_meets_load"] = M["eng_inf_per_s"] >= A.load
M["engine_meets_deadline"] = M["eng_lat_p99_us"] <= A.deadline_us
M["offload"] = (M["saved_ns_inf"] > 0) & M["engine_meets_load"] & M["engine_meets_deadline"]
M = M.sort_values(["family", "macs", "batch", "prec", "tiles"])
M.to_csv(R / "offload_map.csv", index=False)
print(M[["model", "prec", "tiles", "macs", "arm_ns_inf", "eng_host_ns_inf", "saved_ns_inf", "core_share_saved", "eng_inf_per_s", "offload"]].round(3).to_string(index=False))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
sel = M[(M.prec == "fp16") & (M.tiles == M.tiles.max())]
fig, ax = plt.subplots(figsize=(6, 4))
for b, g in sel.groupby("batch"):
    g = g.sort_values("macs")
    ax.plot(g.macs, g.saved_ns_inf, marker="o", label=f"batch {b}")
ax.axhline(0, color="#6B6B6B", lw=1, ls=":")
ax.set_xscale("log"); ax.set_xlabel("Model size (MACs per inference)"); ax.set_ylabel("ARM time saved per inference by offloading (ns)")
ax.set_title("Offload pays above the dotted line", loc="left"); ax.legend()
fig.savefig(R / "offload_saved_time.png"); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 4))
for b, g in sel.groupby("batch"):
    g = g.sort_values("macs"); ax.plot(g.macs, g.eng_inf_per_s, marker="o", label=f"engine, batch {b}")
a1 = M.drop_duplicates("name").sort_values("macs")
ax.plot(a1.macs, a1.arm_inf_per_s_core, color="black", ls="--", marker="s", label="ARM (C/NEON), one core")
ax.axhline(A.load, color="#6B6B6B", lw=1, ls=":")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Model size (MACs per inference)"); ax.set_ylabel("Inferences per second")
ax.legend(); fig.savefig(R / "offload_throughput.png"); plt.close(fig)
print("wrote", R / "offload_map.csv")
