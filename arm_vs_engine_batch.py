"""Track A: ARM sweep (neonbench) vs engine sweep (mlbench) across batch sizes, from board runs.

    python3 arm_vs_engine_batch.py      # writes results/arm_vs_engine_by_batch.csv and results/arm_vs_engine_batch.png

Engine builds with tiles = batch; builds whose engine outputs differ from the fp32 reference (max error > 0.01) are
left out. ratio_block = ARM time per inference / engine full-path latency per inference in the batch (a worker that
waits for each result); cores_to_match = engine inferences/s at 32 requests in flight / one ARM core's inferences/s.
"""
import re
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
R = HERE / "results"
E = pd.read_csv(R / "engine.csv"); N = pd.read_csv(R / "neon.csv"); meta = pd.read_csv(HERE / "models.csv")
macs = meta.drop_duplicates("name").set_index("name")["macs"]
pat = re.compile(r"(?P<name>.+)_(?P<prec>fp16|int8)_t(?P<tiles>\d+)_b(?P<b>\d+)$")
E = pd.concat([E, E["label"].str.extract(pat)], axis=1)
E["tiles"] = E["tiles"].astype(int); E["b"] = E["b"].astype(int)
err = E[E["mode"] == "full"].groupby("label").max_abs_err.max()
E = E[~E.label.isin(set(err[err > 1e-2].index)) & (E.tiles == E.b)]
full = E[E["mode"] == "full"].groupby(["name", "b"], as_index=False).agg(eng_host_ns=("host_ns_inf", "median"), eng_p50_us=("lat_p50_us", "median"))
sat = E[(E["mode"] == "engine") & (E.depth == 32)].groupby(["name", "b"], as_index=False).agg(eng_inf_s=("inf_per_s", "median"))
N["name"] = N.model.str.rsplit("_b", n=1).str[0]
arm = N.groupby(["name", "batch"], as_index=False).agg(arm_ns=("ns_inf", "median"), arm_inf_s=("inf_per_s", "median")).rename(columns={"batch": "b"})
S = arm.merge(full, on=["name", "b"]).merge(sat, on=["name", "b"]); S["macs"] = S["name"].map(macs)
S["ratio_async"] = S.arm_ns / S.eng_host_ns
S["ratio_block"] = S.arm_ns / (S.eng_p50_us * 1e3 / S.b)
S["cores_to_match"] = S.eng_inf_s / S.arm_inf_s
S.to_csv(R / "arm_vs_engine_by_batch.csv", index=False)
print(S.groupby("b")[["ratio_async", "ratio_block", "cores_to_match"]].median().round(2))

kfmt = lambda v, _: f"{v/1e6:g}M" if v >= 1e6 else (f"{v/1e3:g}k" if v >= 1e3 else f"{v:g}")
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
blues = {1: "#4F8FC0", 2: "#2F6FAA", 4: "#1B4F8A", 8: "#08306B"}; marks = {1: "o", 2: "s", 4: "^", 8: "D"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.0), layout="constrained")
SL = S[S["name"].str.startswith("lucid")]                     # lines: Lucid only (families differ in cost per MAC)
for bb, g in SL.groupby("b"):
    g = g.sort_values("macs")
    a1.plot(g.macs, g.ratio_block, marker=marks[bb], color=blues[bb], ms=4.5, lw=1.3, label=f"batch {bb}")
    a2.plot(g.macs, g.cores_to_match, marker=marks[bb], color=blues[bb], ms=4.5, lw=1.3, label=f"batch {bb}")
for ax in (a1, a2):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(kfmt)); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axhline(1, color="#6B6B6B", lw=1, ls=":")
    ax.grid(True, which="major", color="#E5E5E5", lw=0.6); ax.set_axisbelow(True); ax.margins(0.06)
    ax.set_xlabel("Model size (multiply-adds per inference)")
a1.set_ylabel("ARM time / engine latency per inference"); a1.set_title("Waiting for the engine pays above 1", loc="left")
a2.set_ylabel("ARM cores to match engine rate"); a2.set_title("Engine rate in ARM cores (tiles = batch)", loc="left")
h, l = a1.get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=4)
a1.text(-0.16, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=12)
a2.text(-0.16, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=12)
fig.savefig(R / "arm_vs_engine_batch.png"); plt.close(fig)
print("wrote", R / "arm_vs_engine_by_batch.csv", "and", R / "arm_vs_engine_batch.png")
