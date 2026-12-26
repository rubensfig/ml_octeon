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
engb1 = full[(full.b == 1) & (full.tiles == 1) & (full.family == "lucid")].sort_values("macs")
tb = eng[(eng.depth == 32) & (eng.family == "lucid") & (eng.tiles == eng.b)].groupby("b").inf_per_s.agg(["median", "min", "max"])
x = tb.index.values
kfmt = lambda v, _: f"{v/1e6:g}M" if v >= 1e6 else (f"{v/1e3:g}k" if v >= 1e3 else f"{v:g}")

plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titleweight": "normal", "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
a1.plot(L1.macs, L1.arm_ns / 1e3, "o-", color="#C44E00", ms=5, lw=1.6, label="ARM core, C/NEON")
a1.plot(engb1.macs, engb1.p50, "s", color="#4C4C4C", ms=4.5, mfc="white", mew=1.2, label="Engine, worker waits (latency)")
a1.plot(engb1.macs, engb1.host_ns / 1e3, "^", color="#1F5FA8", ms=5, label="Engine, worker overlaps (host CPU)")
a1.set_xscale("log"); a1.set_yscale("log")
a1.xaxis.set_major_formatter(FuncFormatter(kfmt)); a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
a1.set_xlabel("Model size (multiply-adds per inference)"); a1.set_ylabel("ARM core time per inference (µs)")
a1.set_title("Offload saves ARM time for every Lucid size", loc="left")
a1.grid(True, which="major", color="#E5E5E5", lw=0.6); a1.set_axisbelow(True); a1.margins(0.06)
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, handlelength=1.6)
a1.text(-0.18, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=12)
a2.errorbar(x, tb["median"], yerr=[tb["median"] - tb["min"], tb["max"] - tb["median"]], fmt="s-", color="#1F5FA8",
            ms=5, lw=1.6, capsize=3, label="Engine, tiles = batch")
a2.plot(x, tb["median"].iloc[0] * x, ls=":", color="#6B6B6B", lw=1.2, label="Perfect scaling from batch 1")
a2.set_xscale("log", base=2); a2.set_xticks(x); a2.set_xticklabels([str(int(v)) for v in x])
a2.yaxis.set_major_formatter(FuncFormatter(kfmt)); a2.set_ylim(0, None)
a2.set_xlabel("Batch size (= tiles used)"); a2.set_ylabel("Inferences per second")
a2.set_title("Batching across tiles adds throughput", loc="left")
a2.grid(True, axis="y", color="#E5E5E5", lw=0.6); a2.set_axisbelow(True); a2.margins(x=0.08)
a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1)
a2.text(-0.18, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=12)
fig.savefig(R / "offload_board.png"); plt.close(fig)
print("wrote", R / "offload_map_board.csv", "and", R / "offload_board.png")
