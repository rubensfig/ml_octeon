"""Track A, step 0: models, inputs and references for the offload benchmarks (A1-A6).

Writes
  onnx/<name>_bNN.onnx        fixed-batch fp32 ONNX (MLIP operators only: conv, relu, max pool, FC)
  inputs/<shape>.f32          4096 samples (one file per input shape), float32, one sample = prod(input shape without batch)
  ref/<name>_bNN.f32          fp32 outputs of the first batch (onnxruntime), for parity checks
  models.csv                  one row per ONNX: family, size knobs, batch, input/output elements, params, MACs

Model families (all have the same shape class as the traffic models in the project):
  lucid_n{n}_k{k}  Lucid CNN: input [N,1,n,11] (n packets x 11 header features), conv k x (3x11), ReLU,
                   global max pool, FC k->1. n=10, k=64 is the model already run on the board.
  mlp{w}           counter model: [N,13,1,1] -> w -> w -> 5 (FC + ReLU)
  cnn1d            first-8-packet model: [N,3,1,8], conv 16 and 32 (1x3), avg pool, FC 32->5
Weights are random (seeded): timing depends on shapes, not on training; parity is checked against fp32 references.

Inputs come from a small built-in traffic generator (self-contained; same idea as the playground's bngml) so
batches look like traffic, not noise:
  Lucid: per flow, windows of n packets; features [t - t_first, size, up, iat, 0...] min-max scaled per feature.
  mlp:   13 counter features per flow (packets, bytes, rates, sizes per direction over the first second), standardised.
  cnn1d: first 8 packets (size, log iat, direction).

usage: python3 gen_sweep.py [--quick]      (--quick: few sizes, for a first board run)
needs: torch, onnx, onnxruntime, numpy (no other files)
"""
import argparse, os, sys, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, onnx, onnxruntime as ort

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); args = ap.parse_args()
BATCHES = (1, 2, 4, 8) if not args.quick else (1, 8)   # mrvl-tmlc: batch_size <= 8; bigger batches = several ops per enqueue burst (mlbench --depth)
LUCID_N = (10, 20, 50, 100) if not args.quick else (10, 50)
LUCID_K = (8, 16, 32, 64, 128) if not args.quick else (16, 64)
MLP_W = (32, 64, 128, 256) if not args.quick else (32, 128)
NSAMP = 4096
for d in ("onnx", "inputs", "ref", "weights"): (HERE / d).mkdir(exist_ok=True)
torch.manual_seed(0); rng = np.random.default_rng(0)


class Lucid(nn.Module):
    def __init__(s, n, k, f=11):
        # the max over time is a MaxPool2d over the whole conv output (n-2 x 1), not torch.amax:
        # amax exports as ReduceMax, which the MLIP does not run, so the compiler split the model
        # into an MLIP region and an ARM region. Same numbers either way.
        super().__init__(); s.c = nn.Conv2d(1, k, (3, f)); s.p = nn.MaxPool2d((n - 2, 1)); s.f = nn.Linear(k, 1)
    def forward(s, x):
        return s.f(torch.flatten(s.p(torch.relu(s.c(x))), 1))


class MLP(nn.Module):
    def __init__(s, w, fin=13, k=5):
        super().__init__(); s.n = nn.Sequential(nn.Flatten(), nn.Linear(fin, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, k))
    def forward(s, x): return s.n(x)


class CNN1D(nn.Module):
    def __init__(s, k=5):
        super().__init__()
        s.n = nn.Sequential(nn.Conv2d(3, 16, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Conv2d(16, 32, (1, 3), padding=(0, 1)), nn.ReLU(),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, k))
    def forward(s, x): return s.n(x)


def macs(name, n=None, k=None, w=None):
    if name.startswith("lucid"):
        return (n - 2) * k * 3 * 11 + k
    if name.startswith("mlp"):
        return 13 * w + w * w + w * 5
    return 8 * (3 * 16 * 3 + 16 * 32 * 3) + 32 * 5


# ---- inputs from a small built-in traffic generator ----
class Flow:
    def __init__(s, t, size, up):
        s.t, s.size, s.up, s.t0 = t, size, up, t[0]


APPS = {  # mean packet size down/up (B), mean gap (s), share upstream, packets per flow (log-mean)
    "voip": (200, 200, 0.02, 0.5, 6.0), "video": (1300, 120, 0.004, 0.1, 7.5), "web": (900, 300, 0.05, 0.3, 4.0),
    "download": (1450, 80, 0.001, 0.05, 8.5), "gaming": (150, 120, 0.03, 0.45, 6.5), "iot": (120, 100, 1.0, 0.5, 2.5),
}


def make_flows(n=1600, seed=1):
    r = np.random.default_rng(seed); out = []
    names = list(APPS)
    for i in range(n):
        sd, su, gap, pup, lp = APPS[names[i % len(names)]]
        k = int(np.clip(r.lognormal(lp, 0.8), 3, 20000))
        up = r.random(k) < pup
        size = np.where(up, r.normal(su, su * 0.3, k), r.normal(sd, sd * 0.2, k)).clip(60, 1500).astype(np.int32)
        t = np.cumsum(r.exponential(gap, k)) + r.random() * 10
        out.append(Flow(t, size, up))
    return out


flows = make_flows()


def lucid_samples(n):
    out = []
    for f in flows:
        t, s, u = f.t, f.size.astype(float), f.up.astype(float)
        for st in range(0, max(len(t) - n, 0) + 1, n):
            tt, ss, uu = t[st:st + n], s[st:st + n], u[st:st + n]
            if len(tt) < n:
                break
            iat = np.diff(tt, prepend=tt[0])
            x = np.zeros((n, 11), np.float32); x[:, 0] = tt - tt[0]; x[:, 1] = ss; x[:, 2] = uu; x[:, 3] = iat
            out.append(x)
            if len(out) >= NSAMP: break
        if len(out) >= NSAMP: break
    X = np.stack(out)
    mx = X.reshape(-1, 11).max(0); mx[mx == 0] = 1
    X = X / mx
    return X[:, None, :, :].astype(np.float32)  # [S,1,n,11]


def mlp_samples():
    X = []
    for f in flows[:NSAMP]:
        m = f.t <= f.t0 + 1.0; t, sz, up = f.t[m], f.size[m].astype(float), f.up[m]
        dur = max(t[-1] - t[0], 1e-3); feats = [dur]
        for d in (~up, up):
            p, b = d.sum(), sz[d].sum()
            feats += [p, b, p / dur, b / dur, (b / p) if p else 0, sz[d].max() if p else 0]
        X.append(feats)
    X = np.log1p(np.array(X, np.float32))
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X[:, :, None, None].astype(np.float32)


def cnn_samples():
    X = []
    for f in flows[:NSAMP]:
        s = np.zeros((3, 1, 8), np.float32); k = min(8, len(f.t))
        s[0, 0, :k] = f.size[:k] / 1500.0
        s[1, 0, :k] = np.log10(np.diff(f.t[:k], prepend=f.t[0]) + 1e-6) / 6 + 1
        s[2, 0, :k] = f.up[:k]
        X.append(s)
    return np.stack(X)


def tile(X):
    reps = int(np.ceil(NSAMP / len(X))); return np.concatenate([X] * reps)[:NSAMP]


rows = []


def export(name, net, X, knobs, inp):
    net.eval(); X = tile(X)
    if not (HERE / "inputs" / f"{inp}.f32").exists():
        X.astype(np.float32).tofile(HERE / "inputs" / f"{inp}.f32")
    nparams = int(sum(p.numel() for p in net.parameters()))
    # weights for neonbench (C on the ARM): all tensors of state_dict, in its order, as raw fp32
    np.concatenate([t.detach().numpy().ravel() for t in net.state_dict().values()]).astype(np.float32).tofile(
        HERE / "weights" / f"{name}.f32")
    for b in BATCHES:
        p = HERE / "onnx" / f"{name}_b{b:02d}.onnx"
        x = torch.from_numpy(X[:b])
        torch.onnx.export(net, x, str(p), input_names=["x"], output_names=["y"], opset_version=13, dynamo=False)
        onnx.checker.check_model(onnx.load(str(p)))
        y = ort.InferenceSession(str(p)).run(None, {"x": X[:b]})[0]
        assert np.allclose(y, net(x).detach().numpy(), atol=1e-4), name
        y.astype(np.float32).tofile(HERE / "ref" / f"{name}_b{b:02d}.f32")
        rows.append(dict(model=f"{name}_b{b:02d}", input=f"{inp}.f32", family=name.split("_")[0].rstrip("0123456789") or name, name=name, batch=b,
                         in_elems=int(np.prod(X.shape[1:])), out_elems=int(np.prod(y.shape[1:])), params=nparams, **knobs))


for n in LUCID_N:
    Xn = lucid_samples(n)
    for k in LUCID_K:
        export(f"lucid_n{n}_k{k}", Lucid(n, k), Xn, dict(n=n, k=k, w="", macs=macs("lucid", n=n, k=k)), f"lucid_n{n}")
Xm = mlp_samples()
for w in MLP_W:
    export(f"mlp{w}", MLP(w), Xm, dict(n="", k="", w=w, macs=macs("mlp", w=w)), "counters13")
export("cnn1d", CNN1D(), cnn_samples(), dict(n="", k="", w="", macs=macs("cnn1d")), "first8")

import csv
with open(HERE / "models.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print(len(rows), "ONNX models;", len({r['name'] for r in rows}), "architectures; batches", BATCHES)
