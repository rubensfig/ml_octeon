"""Track A, first board results: offload map and figure from mlbench (results/engine.csv) and neonbench
(results/neon.csv) runs on the CN106XX.

    python3 offload_board.py            # writes results/offload_map_board.csv and results/offload_board.png

Leaves out engine builds whose outputs differ from the fp32 reference (max error > 0.01: Lucid at batch 2 on 8 tiles
on 26 Dec 2026). Repeated runs of one build are combined by their median.
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
R = HERE / "results"
E = pd.read_csv(R / "engine.csv"); N = pd.read_csv(R / "neon.csv"); meta = pd.read_csv(HERE / "models.csv")
macs = meta.drop_duplicates("name").set_index("name")["macs"]

pat = re.compile(r"(?P<name>.+)_(?P<prec>fp16|int8)_t(?P<tiles>\d+)_b(?P<b>\d+)$")
E = pd.concat([E, E["label"].str.extract(pat)], axis=1)
E["tiles"] = E["tiles"].astype(int); E["b"] = E["b"].astype(int)
E["family"] = E["name"].str.extract(r"^(lucid|mlp|cnn1d)")[0]; E["macs"] = E["name"].map(macs)
err = E[E["mode"] == "full"].groupby("label").max_abs_err.max()
bad = set(err[err > 1e-2].index)
print("left out (engine output differs from reference):", len(bad))
E = E[~E.label.isin(bad)]
agg = dict(inf_per_s=("inf_per_s", "median"), p50=("lat_p50_us", "median"), host_ns=("host_ns_inf", "median"))
key = ["label", "name", "family", "b", "tiles", "macs"]
full = E[E["mode"] == "full"].groupby(key, as_index=False).agg(**agg)
eng = E[E["mode"] == "engine"].groupby(key + ["depth"], as_index=False).agg(**agg)

N["name"] = N.model.str.rsplit("_b", n=1).str[0]; N["macs"] = N["name"].map(macs)
arm = N[N.batch == 1].groupby(["name", "macs"], as_index=False).agg(arm_ns=("ns_inf", "median"))   # median over repeated runs
f1 = full[(full.b == 1) & (full.tiles == 1)][["name", "host_ns", "p50"]].rename(columns={"host_ns": "eng_host_ns", "p50": "eng_lat_us"})
J = arm.merge(f1, on="name").sort_values("macs")
J["saved_async_ns"] = J.arm_ns - J.eng_host_ns          # worker overlaps the engine
J["saved_block_ns"] = J.arm_ns - J.eng_lat_us * 1e3     # worker waits for each result
J["core_async_16k"] = J.saved_async_ns * 1e-9 * 16000
J["core_block_16k"] = J.saved_block_ns * 1e-9 * 16000
J.to_csv(R / "offload_map_board.csv", index=False)
print(J.round(3).to_string(index=False))

J["family"] = J["name"].str.extract(r"^(lucid|mlp|cnn1d)")[0]
L1 = J[J.family == "lucid"]                                      # panel a: Lucid only (families differ in cost per MAC)
from matplotlib.lines import Line2D
J["family"] = J["name"].str.extract(r"^(lucid|mlp|cnn1d)")[0]
L = J[J.family == "lucid"]; C = J[J.family == "cnn1d"]; Mm = J[J.family == "mlp"]   # families drawn apart (cost per MAC differs)
tb = eng[(eng.depth == 32) & (eng.tiles == eng.b)].groupby(["family", "b"]).inf_per_s.median().unstack(0)
x = tb.index.values
kfmt = lambda v, _: f"{v/1e6:g}M" if v >= 1e6 else (f"{v/1e3:g}k" if v >= 1e3 else f"{v:g}")
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titleweight": "normal", "savefig.dpi": 400, "savefig.bbox": "tight"})
ORG, GRY, BLU = "#C44E00", "#4C4C4C", "#1F5FA8"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.7), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
a1.plot(L.macs, L.arm_ns / 1e3, "o-", color=ORG, ms=5, lw=1.6)
a1.plot(L.macs, L.eng_lat_us, "o", color=GRY, ms=4.5, mfc="white", mew=1.2)
a1.plot(L.macs, L.eng_host_ns / 1e3, "o", color=BLU, ms=4.5)
a1.plot(Mm.macs, Mm.arm_ns / 1e3, "v--", color=ORG, ms=6, lw=1.2)          # MLP: no batch-1 engine run
a1.plot(C.macs, C.arm_ns / 1e3, "D", color=ORG, ms=6.5)
a1.plot(C.macs, C.eng_lat_us, "D", color=GRY, ms=6, mfc="white", mew=1.3)
a1.plot(C.macs, C.eng_host_ns / 1e3, "D", color=BLU, ms=6)
a1.set_xscale("log"); a1.set_yscale("log")
a1.xaxis.set_major_formatter(FuncFormatter(kfmt)); a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
a1.set_xlabel("Model size (multiply-adds per inference)"); a1.set_ylabel("ARM core time per inference (µs)")
a1.set_title("Batch 1: offload saves ARM time for each model", loc="left")
a1.grid(True, which="major", color="#E5E5E5", lw=0.6); a1.set_axisbelow(True); a1.margins(0.06)
hs = [Line2D([], [], color=ORG, marker="o", lw=1.6, label="ARM core, C/NEON"),
      Line2D([], [], color=GRY, marker="o", mfc="white", ls="none", label="Engine, worker waits"),
      Line2D([], [], color=BLU, marker="o", ls="none", label="Engine, worker overlaps (host CPU)"),
      Line2D([], [], color="#6B6B6B", marker="o", ls="none", label="Lucid (20 sizes)"),
      Line2D([], [], color="#6B6B6B", marker="D", ls="none", label="1D-CNN"),
      Line2D([], [], color="#6B6B6B", marker="v", ls="--", label="MLP (ARM only at batch 1)")]
a1.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2, handlelength=1.8)
a1.text(-0.18, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=12)
for f, mk, ls, lab in (("lucid", "o", "-", "Lucid (median of 20)"), ("cnn1d", "D", "-", "1D-CNN"), ("mlp", "v", "--", "MLP (median of 4)")):
    if f in tb:
        y = tb[f].dropna(); a2.plot(y.index, y.values, marker=mk, ls=ls, color=BLU, ms=5.5, lw=1.5, label=lab)
a2.set_xscale("log", base=2); a2.set_xticks(x); a2.set_xticklabels([str(int(v)) for v in x])
a2.yaxis.set_major_formatter(FuncFormatter(kfmt)); a2.set_ylim(0, None)
a2.set_xlabel("Batch size (= tiles used)"); a2.set_ylabel("Engine inferences per second")
a2.set_title("Batching across tiles adds throughput", loc="left")
a2.grid(True, axis="y", color="#E5E5E5", lw=0.6); a2.set_axisbelow(True); a2.margins(x=0.08)
a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=1)
a2.text(-0.18, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=12)
fig.savefig(R / "offload_board.png"); plt.close(fig)
print("wrote", R / "offload_map_board.csv", "and", R / "offload_board.png")
