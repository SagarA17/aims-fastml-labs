"""Starter code for every team notebook (Chit 2: anomaly trigger on a Level-1 FPGA).
PyTorch + Brevitas, the same route as the hls4ml-tutorial (1b_train_pytorch, 2b_brevitas): PyTorch model -> QONNX -> hls4ml -> FPGA.

    from teamtools import *
    Xtr, _ = load("train", 500_000);  Xva, yva = load("val")
    prep = Pow2Scale().fit(Xtr);      xtr, xva = prep(Xtr), prep(Xva)
    model = make_score_ae([57, 32, 8, 32, 57], bits=8, weights=loss_weights(xtr))
    train(model, xtr, epochs=10)
    eff = evaluate(predict(model, xva), yva)            # TPR at FPR 1e-5, per signal
    record("my-design", part="3_my-design", seed=0, eff=eff, cost=cost(model))
    save_model(model, "my-design-s0", "score_ae", dict(sizes=[57, 32, 8, 32, 57], bits=8), prep=prep, metrics=eff)

For repeated experiments, use ExperimentConfig + run_experiment instead of copying the seed/train/evaluate loop.
For a grid of input representations x learning rates x seeds (plus several readouts per model), use sweep().

Sections: data · preprocessing · models · training · scoring · results · sharing models · FPGA
"""
import csv
from dataclasses import dataclass
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent                     # team/
ROOT = HERE.parent                                         # repo root: common/, capstone/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capstone.data.adc2021 import FPR, SIGNALS, efficiency_at_fpr

DATA, MODELS, RESULTS, ZOO = HERE / "data" / "adc2021", HERE / "models", HERE / "results", HERE / "zoo"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The chit card. LUT limit = 1.5 x the baseline's synthesized LUTs (number from the instructor).
BUDGET = dict(clock_mhz=200, ii_cycles=5, latency_cycles=50, dsps=1000, reuse_factor=5, fpr=FPR)

@dataclass(frozen=True)
class ExperimentConfig:
    """Settings shared by repeatable train/evaluate runs."""

    name: str
    part: int = 1
    seeds: tuple = (0, 1, 2)
    epochs: int = 10
    batch_size: int = 1024
    learning_rate: float = 3e-3
    fpr: float = FPR


# ---------------------------------------------------------------- data
def load(split="train", max_items=None):
    """(X, y) for "train" | "val" | "test" from team/data/ (the course's fixed splits). y is None for train;
    0 = background, 1..4 = SIGNALS[y-1]. Score val/test on the FULL split (the 1e-5 threshold needs all the background)."""
    path = DATA / f"{split}.npz"
    if not path.exists():                                  # fallback: the course loader (downloads once)
        from capstone.data.adc2021 import load as course_load
        return course_load(split, max_items)
    with np.load(path) as z:
        X = z["X"][:max_items].copy() if max_items else z["X"]      # copy: a slice would keep the whole split in memory
        y = None if split == "train" else (z["y"][:max_items] if max_items else z["y"]).astype(np.int64)
    return np.ascontiguousarray(X), y


def lepton_count_score(X_raw):
    """No-ML reference: number of leptons, ties broken by their total pT. Takes RAW (unscaled) inputs."""
    pt = np.asarray(X_raw)[:, 0::3]
    return (pt[:, 1:9] > 0).sum(1) + 1e-3 * pt[:, 1:9].sum(1)


# ---------------------------------------------------------------- preprocessing (outside the model)
class Pow2Scale:
    """The baseline's scaling: pT, eta, phi each divided by a power of two (from the 99.9% quantile of non-empty values).
    Fit on TRAIN only. Your own preprocessing: same interface (fit, __call__, to_dict) + register_prep()."""
    name = "pow2"

    def __init__(self, scale=None):
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float32)

    def fit(self, X):
        kind = np.arange(X.shape[1]) % 3                   # 0 = pT, 1 = eta, 2 = phi
        s = []
        for k in range(3):
            v = np.abs(X[:, kind == k])
            s.append(2.0 ** np.ceil(np.log2(np.quantile(v[v != 0], 0.999))))
        self.scale = np.asarray(s, dtype=np.float32)[kind]
        return self

    def __call__(self, X):
        return (np.asarray(X) / self.scale).astype(np.float32)

    def to_dict(self):
        return dict(name=self.name, scale=self.scale.tolist())


PREPS = {"pow2": Pow2Scale}


def register_prep(cls):
    PREPS[cls.name] = cls


def prep_from_dict(d):
    d = dict(d)
    return PREPS[d.pop("name")](**d)


# ---------------------------------------------------------------- models
def make_ae(sizes=(57, 32, 8, 32, 57), bits=8, seed=0):
    """Quantized autoencoder (Brevitas, converts to hls4ml): the course builder qat_mlp with the same bits everywhere."""
    from common.compress import qat_mlp
    torch.manual_seed(seed)
    return qat_mlp([(bits, bits)] * (len(sizes) - 1), tuple(sizes))


def _diff_quant(bits=16, max_abs=8.0):
    """A fixed (not learned) signed fixed-point quantizer covering [-max_abs, max_abs): nothing to train or calibrate."""
    from brevitas.inject.enum import ScalingImplType
    from brevitas.quant import Int8ActPerTensorFixedPoint

    class DiffQuant(Int8ActPerTensorFixedPoint):
        bit_width = bits
        scaling_impl_type = ScalingImplType.CONST
        max_val = max_abs
        min_val = -max_abs
    return DiffQuant


class ScoreModel(nn.Module):
    """An autoencoder and its anomaly score in ONE model (the chit rule: the FPGA outputs the score itself).
    forward(x) = mean_i w_i (xq_i - AE(x)_i)^2, xq = the AE's quantized input: what the FPGA computes. Output (N, 1).
    loss(x)    = mean_i w_i (x_i - AE(x)_i)^2 against the float input: the baseline's training loss (train() uses it).
    `ae` must start with its input quantizer (true for qat_mlp / make_ae). Other designs: same idea, your own forward."""

    def __init__(self, ae, weights, score_bits=16):
        super().__init__()
        import brevitas.nn as qnn
        from brevitas.quant import Int8BiasPerTensorFixedPointInternalScaling, Int8WeightPerTensorFixedPoint
        self.ae = ae
        n = len(weights)
        self.register_buffer("w", torch.as_tensor(np.asarray(weights, dtype=np.float32)))
        # d*d is computed as d * q(d): the ONNX export clean-up mis-names a node whose two inputs are the same tensor (hls4ml
        # then fails). q is a FIXED 16-bit quantizer (range +-8, saturating): it also fixes the precision of d^2 on the FPGA.
        self.dq = qnn.QuantIdentity(act_quant=_diff_quant(score_bits))
        # the weighted mean as one tiny fixed layer (57 multipliers), quantized like the AE's own layers so it exports to QONNX
        # and hls4ml the same way; 16-bit weights so that small loss weights don't round to zero.
        self.score = qnn.QuantLinear(n, 1, bias=True, weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=score_bits,
                                     bias_quant=Int8BiasPerTensorFixedPointInternalScaling, bias_bit_width=score_bits)
        with torch.no_grad():
            self.score.weight.copy_(self.w.view(1, n) / n)
            self.score.bias.zero_()
        self.score.requires_grad_(False)

    def forward(self, x):
        xq = self.ae[0](x)
        d = xq - self.ae[1:](xq)
        return self.score(d * self.dq(d))

    def loss(self, x):
        # target = the FLOAT input: with its own quantized input as the target, the model learns to clip that input and cheat
        return ((self.ae(x) - x) ** 2 * self.w).mean()


def loss_weights(x):
    """1 / variance per input, normalised to mean 1 (as in the baseline): every input counts equally in the score."""
    w = 1 / (np.asarray(x).var(0) + 1e-4)
    return (w / w.mean()).astype(np.float32)


def make_score_ae(sizes=(57, 32, 8, 32, 57), bits=8, weights=None, seed=0):
    """make_ae + ScoreModel. weights=None -> ones (load_model restores the saved weights)."""
    return ScoreModel(make_ae(sizes, bits, seed), np.ones(sizes[0], np.float32) if weights is None else weights)


# ---------------------------------------------------------------- training
def train(model, x, epochs=10, bs=1024, lr=3e-3, seed=0, loss_fn=None, device=DEVICE, verbose=True):
    """Adam + cosine schedule. Default loss: model.loss(xb) if the model has one (ScoreModel: the baseline's weighted MSE),
    else the model's output averaged. loss_fn(model, xb) -> scalar to use another loss. Returns the model on the CPU, in eval mode."""
    torch.manual_seed(seed)
    model.to(device).train()
    X = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(X) / bs))
    for ep in range(epochs):
        perm, total = torch.randperm(len(X), device=device), 0.0
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            if loss_fn is not None:
                loss = loss_fn(model, xb)
            else:
                loss = model.loss(xb) if hasattr(model, "loss") else model(xb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(xb)
        if verbose:
            print(f"epoch {ep + 1}/{epochs}  loss {total / len(X):.3e}")
    return model.cpu().eval()


def prune_ae(model, amount):
    """Magnitude pruning of the autoencoder's weights (global, the score layer untouched). Keep training afterwards:
    the zeros stay zero. On an FPGA a zero weight is a multiplier that is never built."""
    from common.compress import prune_global
    prune_global(model.ae if isinstance(model, ScoreModel) else model, amount)
    return model


def strip_pruning(model):
    """Make pruning permanent. Call it before save_model and to_hls."""
    import torch.nn.utils.prune as tprune
    for m in model.modules():
        if hasattr(m, "weight_orig"):
            tprune.remove(m, "weight")
    return model


# ---------------------------------------------------------------- scoring
@torch.no_grad()                                           # not inference_mode: it breaks the QONNX export of Brevitas models
def predict(model, x, bs=65536, device=DEVICE):
    """Model outputs for a numpy array, in chunks. One score per event for a ScoreModel."""
    model.to(device).eval()
    out = torch.cat([model(torch.as_tensor(x[i:i + bs], device=device)).float().cpu() for i in range(0, len(x), bs)]).numpy()
    model.cpu()
    return out[:, 0] if out.ndim == 2 and out.shape[1] == 1 else out


def evaluate(score, y, fpr=FPR):
    """TPR per signal at background FPR 1e-5 (higher score = more anomalous)."""
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    if len(score) != len(y):
        raise ValueError(f"{len(score)} scores for {len(y)} events")
    return efficiency_at_fpr(score, y, fpr)


def cost(model, input_shape=(57,), rfs=(1, 5)):
    """Counted cost before synthesis: params, MACs, non-zero weights, multipliers at each RF (ceil(non-zero/RF) per layer,
    as hls4ml's dense_summary). Multipliers ~ DSPs (below ~10 bits they may become LUTs). Real numbers: C-synthesis."""
    from common.budget import profile
    p = profile(model, input_shape)
    nz = []
    for m in model.modules():
        w = getattr(m, "weight", None)
        if w is None or w.dim() < 2:
            continue
        if hasattr(m, "quant_weight"):                     # Brevitas: count weights that are non-zero after quantization
            qw = m.quant_weight()
            w = qw.value if hasattr(qw, "value") else qw
        nz.append(int((w.detach() != 0).sum()))
    out = dict(params=p["params"], macs=p["macs"], nonzero_weights=sum(nz))
    out.update({f"mults_rf{rf}": sum(math.ceil(n / rf) for n in nz) for rf in rfs})
    return out


# ---------------------------------------------------------------- budget (is the design inside the chit card?)
def _estimate_latency(model, reuse_factor, pipeline=3):
    """First-order cycles per event: ceil(out_features / RF) MAC passes + `pipeline` cycles per dense layer
    (the lecture's RF + 3 is the special case out_features == RF). Assumes io_parallel, strategy="Latency"."""
    layers = []
    for m in model.modules():
        w = getattr(m, "weight", None)
        if w is None or w.dim() < 2:
            continue
        passes = math.ceil(w.shape[0] / reuse_factor)
        layers.append(dict(layer=type(m).__name__, out_features=int(w.shape[0]), cycles=passes + pipeline))
    return sum(l["cycles"] for l in layers), layers


def check_budget(model=None, input_shape=(57,), reuse_factor=None, dsp=None, lut=None, ii_cycles=None,
                 latency_cycles=None, baseline_lut=None, verbose=True):
    """Is the design inside the chit card? Estimate before synthesis, check the real numbers after.

    Card: II <= 5 cycles @ 200 MHz, latency <= 50 cycles, <= 1,000 DSPs, LUTs <= 1.5 x baseline (RF 5).

    - Pass a model for the pre-synthesis estimate: DSPs = cost(model)["mults_rf<RF>"] (non-zero weights / RF),
      latency = sum(ceil(out/RF) + 3) over dense layers, II = RF (the lecture rule).
    - Pass the C-synthesis numbers (dsp=, lut=, ii_cycles=, latency_cycles=) to check the real design. Any value
      you pass wins over the estimate.
    - LUTs are only checked when both lut= and baseline_lut= are known (the baseline count comes from the
      instructor). Set baseline_lut in BUDGET once you have it and every later call picks it up.

        check_budget(model)                                   # before synthesis
        check_budget(model, reuse_factor=5)                   # another RF
        check_budget(dsp=..., lut=..., ii_cycles=..., latency_cycles=..., baseline_lut=...)

    Returns dict(ok, checks, cost, latency_layers). `ok` is True when every *known* number fits; fields still
    waiting on synthesis are reported but do not fail the check. Multipliers ~ DSPs only above ~10 bits; below
    that some move to LUTs, so treat both columns as estimates until synthesis.
    """
    rf = BUDGET["reuse_factor"] if reuse_factor is None else int(reuse_factor)
    if baseline_lut is None:
        baseline_lut = BUDGET.get("baseline_lut")            # absent until the instructor gives the number
    c, latency_layers = None, []
    if model is not None:
        c = cost(model, input_shape=input_shape, rfs=(rf,))
        if dsp is None:
            dsp = c[f"mults_rf{rf}"]
        if latency_cycles is None:
            latency_cycles, latency_layers = _estimate_latency(model, rf)
        if ii_cycles is None:
            ii_cycles = rf

    checks = []

    def chk(name, value, limit, estimated=False):
        checks.append(dict(name=name, value=None if value is None else float(value),
                           limit=None if limit is None else float(limit), estimated=estimated,
                           ok=None if value is None or limit is None else bool(value <= limit)))

    chk(f"DSPs (multipliers @ RF{rf})", dsp, BUDGET["dsps"], estimated=model is not None and dsp == c[f"mults_rf{rf}"])
    chk("latency [cycles]", latency_cycles, BUDGET["latency_cycles"], estimated=bool(latency_layers))
    chk("II [cycles]", ii_cycles, BUDGET["ii_cycles"], estimated=model is not None and ii_cycles == rf)
    chk("LUTs", lut, None if baseline_lut is None else 1.5 * baseline_lut)

    if all(ch["ok"] is None for ch in checks):
        raise ValueError("nothing to check: pass a model, or the synthesis numbers (dsp=, lut=, ii_cycles=, latency_cycles=)")

    ok = all(ch["ok"] for ch in checks if ch["ok"] is not None)
    labels = [ch["name"] + (" (est.)" if ch["estimated"] else "") for ch in checks]
    width = max(len(s) for s in labels) + 2
    if verbose:
        pending = [lab for lab, ch in zip(labels, checks) if ch["ok"] is None]
        print("BUDGET: " + ("FITS" if ok else "DOES NOT FIT")
              + (f"   (waiting on synthesis: {', '.join(pending)})" if pending else ""))
        for lab, ch in zip(labels, checks):
            v = "?" if ch["value"] is None else f"{ch['value']:,.0f}"
            lim = "?" if ch["limit"] is None else f"{ch['limit']:,.0f}"
            if ch["ok"] is None:
                print(f"  --   {lab:<{width}} {v:>12} / {lim:>12}")
            else:
                print(f"  {'OK ' if ch['ok'] else 'OVER'} {lab:<{width}} {v:>12} / {lim:>12}"
                      f"  ({100 * ch['value'] / ch['limit']:5.1f}%)")
        if latency_layers:
            detail = " + ".join(str(l["cycles"]) for l in latency_layers)
            print(f"  latency estimate: {latency_cycles} cycles = {detail}"
                  "  (ceil(out/RF) + 3 per layer; synthesis decides)")
    return dict(ok=ok, checks=checks, cost=c, latency_layers=latency_layers)


# ---------------------------------------------------------------- results (one CSV per part: no merge conflicts)
TPR_COLS = ["tpr_A4l", "tpr_LQbtau", "tpr_h0tautau", "tpr_hpmtaunu"]          # same order as SIGNALS
COST_COLS = ["params", "macs", "nonzero_weights", "mults_rf1", "mults_rf5"]
COLUMNS = ["time", "name", "part", "split", "seed"] + TPR_COLS + COST_COLS + ["notes"]
SYNTH_COLUMNS = ["time", "design", "reuse_factor", "latency_cycles", "ii_cycles", "dsp", "lut", "ff", "bram", "predicted_mults", "notes"]


def _append(path, columns, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow(row)


def record(name, part, seed, eff, cost=None, split="val", notes=""):
    """Add one run to results/part<part>.csv. Choose designs on val; split="test" only in part 6."""
    if split == "test" and str(part) != "6":
        print("warning: test numbers belong to part 6; choose designs on val")
    row = dict(time=time.strftime("%Y-%m-%d %H:%M"), name=name, part=part, split=split, seed=seed, notes=notes)
    row.update({c: round(float(eff[s]), 6) for c, s in zip(TPR_COLS, SIGNALS)})
    row.update({c: (cost or {}).get(c, "") for c in COST_COLS})
    _append(RESULTS / f"part{part}.csv", COLUMNS, row)
    print(f"recorded {name} s{seed} ({split}): " + ", ".join(f"{s} {100 * eff[s]:.3f}%" for s in SIGNALS))


def record_synthesis(design, reuse_factor, latency_cycles, ii_cycles, dsp, lut, ff="", bram="", predicted_mults="", notes=""):
    """Log the numbers the instructor sends back after C-synthesis (results/synthesis.csv)."""
    _append(RESULTS / "synthesis.csv", SYNTH_COLUMNS, dict(time=time.strftime("%Y-%m-%d %H:%M"), design=design, reuse_factor=reuse_factor,
            latency_cycles=latency_cycles, ii_cycles=ii_cycles, dsp=dsp, lut=lut, ff=ff, bram=bram, predicted_mults=predicted_mults, notes=notes))


def load_results(split="val"):
    import pandas as pd
    files = [p for p in sorted(RESULTS.glob("part*.csv")) if p.stat().st_size > 0]
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    return df[df["split"] == split] if split else df


def summary(split="val"):
    """Mean and std over seeds (TPR in %), one row per design. A difference is real only if it beats ~2x the larger std.

    Designs recorded by sweep() carry the readout in the name (e.g. 'sweep1-raw-lr0.003-s0-mean'); group by design, not by name.
    """
    df = load_results(split)
    if df.empty:
        print("no results yet")
        return df
    design = df["name"].astype(str).str.replace(r"-(mean|max|top5|quartic|per_object)$", "", regex=True)
    g = df.groupby(design)
    out = g[TPR_COLS].mean().mul(100).round(3)
    for c in TPR_COLS:
        out[c + "_std"] = g[c].std().mul(100).round(3)
    out["seeds"] = g.size()
    out["mults_rf5"] = g["mults_rf5"].first()
    return out.sort_values("tpr_A4l", ascending=False)


def plot_front(split="val", cost_col="mults_rf5"):
    """TPR (4 signals) vs cost, mean +- std over seeds, with the 1000-DSP line (multipliers ~ DSPs)."""
    import matplotlib.pyplot as plt
    s = summary(split)
    if len(s) == 0:
        return None
    fig, ax = plt.subplots(1, 4, figsize=(18, 4), sharex=True)
    for a, c, sig in zip(ax, TPR_COLS, SIGNALS):
        a.errorbar(s[cost_col], s[c], yerr=s[c + "_std"].fillna(0), fmt="o", capsize=3)
        for n, row in s.iterrows():
            a.annotate(n, (row[cost_col], row[c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        a.axvline(BUDGET["dsps"], ls="--", c="r", lw=1)
        a.set_xscale("log"); a.set_title(sig); a.set_xlabel(cost_col); a.grid(alpha=0.3)
    ax[0].set_ylabel(f"TPR at FPR {FPR:g} [%]")
    plt.tight_layout()
    return ax


# ---------------------------------------------------------------- sharing models (team/models/<name>/)
BUILDERS = {"score_ae": make_score_ae, "ae": make_ae}


def register_builder(name, fn):
    """Make an architecture rebuildable by name: fn(**kwargs) -> nn.Module. Put the call in team/zoo/<your_name>.py."""
    BUILDERS[name] = fn


def _import_zoo():
    for p in sorted(ZOO.glob("*.py")):
        if p.stem not in sys.modules:
            spec = importlib.util.spec_from_file_location(p.stem, p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[p.stem] = mod
            spec.loader.exec_module(mod)


def save_model(model, name, builder, kwargs, prep=None, owner="", metrics=None, notes=""):
    """Write team/models/<name>/weights.pt + model.json (how to rebuild it, its preprocessing, its numbers). Commit the folder."""
    d = MODELS / name
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "weights.pt")
    meta = dict(name=name, builder=builder, kwargs=kwargs, prep=prep.to_dict() if prep is not None else None, owner=owner, notes=notes,
                metrics={k: float(v) for k, v in (metrics or {}).items()}, saved=time.strftime("%Y-%m-%d %H:%M"))
    (d / "model.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"saved team/models/{name} ({(d / 'weights.pt').stat().st_size / 1e3:.0f} kB)")



def run_experiment(config, make_model, x_train, x_val, y_val, *, prep=None, builder=None,
                   model_kwargs=None, owner="", save_models=False, save_results=True, verbose=False):
    """Train one model per seed, measure it, and optionally save the results and model.

    make_model(seed) builds a fresh model. The arrays must already use the same input
    representation; pass its prep object so the saved model can preprocess future inputs.
    """
    import pandas as pd

    if not config.seeds:
        raise ValueError("ExperimentConfig.seeds must contain at least one seed")
    if save_models and builder is None:
        raise ValueError("Set builder when save_models=True")

    rows = []
    for seed in config.seeds:
        model = make_model(seed)
        train(
            model,
            x_train,
            epochs=config.epochs,
            bs=config.batch_size,
            lr=config.learning_rate,
            seed=seed,
            verbose=verbose,
        )
        eff = evaluate(predict(model, x_val), y_val, fpr=config.fpr)
        model_cost = cost(model, input_shape=(x_train.shape[1],))

        if save_results:
            record(config.name, part=config.part, seed=seed, eff=eff, cost=model_cost)
        if save_models:
            save_model(
                model,
                f"{config.name}-s{seed}",
                builder,
                model_kwargs or {},
                prep=prep,
                owner=owner,
                metrics=eff,
            )

        rows.append({"seed": seed, **eff, **model_cost})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sweeps (representations x LR x seeds, + readouts)
def _contribs(model, x, bs=100_000, device=DEVICE):
    """Per-input contributions w_i * d_i^2 of a ScoreModel, in chunks (the score is their mean)."""
    model.to(device).eval()
    w = model.w.detach().cpu().numpy()
    out = []
    for i in range(0, len(x), bs):
        with torch.no_grad():
            xq = model.ae[0](torch.as_tensor(x[i:i + bs], device=device))
            d = xq - model.ae[1:](xq)
            d = d.value if hasattr(d, "value") else d
        out.append(w * d.float().cpu().numpy() ** 2)
    model.cpu()
    return np.concatenate(out)


def _score_variants(c, n_obj, modes):
    """Different readouts from the SAME per-input contributions: no retraining, only a different reduction."""
    out = {}
    for mode in modes:
        if mode == "mean":
            out[mode] = c.mean(1)
        elif mode == "max":
            out[mode] = c.max(1)
        elif mode == "top3":
            out[mode] = np.sort(c, 1)[:, -3:].mean(1)
        elif mode == "top5":
            out[mode] = np.sort(c, 1)[:, -5:].mean(1)
        elif mode == "quartic":
            out[mode] = (c ** 2).sum(1)                 # soft-max: emphasises large per-input errors
        elif mode == "per_object":
            out[mode] = c.mean(1) / np.maximum(n_obj, 1)  # error per object, not per event
        else:
            raise ValueError(f"unknown score mode '{mode}': mean, max, top3, top5, quartic, per_object")
    return out


def sweep(parts_list=(("raw",), ("raw", "geo"), ("raw", "counts")),
          lrs=(3e-3, 1e-3),
          seeds=(0, 1, 2),
          epochs=20,
          bits=8,
          score_modes=("mean", "max", "top5", "quartic", "per_object"),
          train_limit=500_000,
          sizes_fn=None,
          width=None,
          weights_fn=None,
          loss_fn=None,
          name="sweep",
          part="3_sweep",
          save_models=False,
          skip_existing=False,
          skip_over_budget=False,
          reuse_factor=None,
          device=None,
          verbose=True):
    """Sweep input representations x learning rates x seeds, then several readouts on the same models.

    What it does per (parts, lr, seed):
      1. builds the representation from zoo/representations.py (raw / counts / geo / topo blocks),
      2. trains one ScoreModel with teamtools.train,
      3. evaluates mean, max, top-k, quartic and per-object readouts from the SAME trained model
         (no retraining: the per-input errors are shared),
      4. records every readout in results/part<part>.csv with its cost and budget verdict.

    parts_list: tuples of blocks, e.g. (("raw",), ("raw", "geo"), ("geo",)). Features are computed ONCE.
    lrs:        learning rates to try.
    seeds:      same seeds for every config (paired comparison).
    score_modes: readouts from _score_variants; default mean/max/top5/quartic/per_object.
    train_limit: events used for training (500k is a good sweep; None = all 2M for the winner).
    width:      optional hidden width; sizes_fn overrides it. Default R.ae_sizes(dim).
    weights_fn: optional xtr -> loss weights (e.g. lepton x2); default loss_weights(xtr).
    loss_fn:    optional (model, xb) -> loss (e.g. a denoising loss); default model.loss.
    skip_existing / skip_over_budget: resume a sweep, or drop configs above 1000 multipliers.
    device:      "cuda" / "cpu"; None = teamtools.DEVICE (auto). The device actually used is printed at the start.
    Returns (rows, summary): per-run DataFrame, and mean/std over seeds ranked by the part1 selection score.

        rows, summ = sweep(parts_list=[("raw",), ("raw", "geo")], lrs=[3e-3, 1e-3], epochs=30)
        rows, summ = sweep(width=28, train_limit=None, score_modes=("mean", "max", "quartic"))
    """
    import gc
    import pandas as pd
    sys.path[:0] = [str(ZOO), str(HERE / "topology")]
    import geofeat as G
    import representations as R

    rf = BUDGET["reuse_factor"] if reuse_factor is None else int(reuse_factor)
    dev = DEVICE if device is None else device
    if verbose:
        print(f"torch {torch.__version__} | cuda build {torch.version.cuda} | is_available {torch.cuda.is_available()}"
              + (f" | {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "")
              + f"\ntraining on: {dev}")
    if sizes_fn is None:
        sizes_fn = R.ae_sizes if width is None else (
            lambda d: [d, width, max(2, width // 4), width, d] if d >= 32 else R.ae_sizes(d))

    Xtr, _ = load("train", train_limit)
    Xva, yva = load("val")
    ref = evaluate(lepton_count_score(Xva), yva)
    n_obj = (Xva[:, 0::3] > 0).sum(1)                    # filled slots, from the raw input

    need_feat = any(p != "raw" for parts in parts_list for p in parts)
    Ftr = Fva = None
    if need_feat:
        if verbose:
            print("computing geo/topo features once (train + val) ...")
        Ftr, Fva = G.features(Xtr), G.features(Xva)

    seen = set()
    if skip_existing:
        old = load_results()
        if len(old):
            for _, r in old.iterrows():
                design = re.sub(r"-(mean|max|top5|quartic|per_object)$", "", str(r["name"]))
                seen.add((design, int(r["seed"])))

    rows = []
    for parts in parts_list:
        parts = tuple(parts)
        rep = R.Representation(parts).fit(Xtr, Ftr)
        xtr, xva = rep(Xtr, Ftr), rep(Xva, Fva)
        d = rep.dim
        sizes = sizes_fn(d)
        w = loss_weights(xtr) if weights_fn is None else weights_fn(xtr)
        slug = "-".join(parts)

        probe = make_score_ae(sizes, bits, weights=w, seed=0)     # cost is architecture-only: check before training
        mults = cost(probe, (d,), rfs=(rf,))[f"mults_rf{rf}"]
        del probe
        over = mults > BUDGET["dsps"]
        if over and skip_over_budget:
            print(f"skip {slug}: {mults} mults @ RF{rf} > {BUDGET['dsps']}")
            del xtr, xva
            continue
        if verbose:
            print(f"\n=== {slug}: {d} inputs, sizes {sizes}, {mults} mults @ RF{rf}"
                  + ("   ** OVER BUDGET **" if over else ""))

        for lr in lrs:
            for seed in seeds:
                run_name = f"{name}-{slug}-lr{lr:g}"
                design = f"{run_name}-s{seed}"
                if (design, seed) in seen:
                    continue
                if verbose:
                    print(f"  -> {design} (lr {lr:g}, seed {seed}, epochs {epochs}) ...", flush=True)
                model = make_score_ae(sizes, bits, weights=w, seed=seed)
                train(model, xtr, epochs=epochs, lr=lr, seed=seed, loss_fn=loss_fn, device=dev, verbose=False)

                c = _contribs(model, xva, device=dev)
                variants = _score_variants(c, n_obj, score_modes)
                cm = cost(model, (d,))
                b = check_budget(model, input_shape=(d,), reuse_factor=rf, verbose=False)
                lat = next((ch["value"] for ch in b["checks"] if ch["name"].startswith("latency")), None)

                for mode, s in variants.items():
                    rec_name = f"{run_name}-{mode}"
                    if (rec_name, seed) in seen:
                        continue
                    eff = evaluate(s, yva)
                    record(rec_name, part=part, seed=seed, eff=eff, cost=cm)
                    rows.append(dict(run_name=f"{run_name}-s{seed}", label=slug, parts="+".join(parts), dim=d, lr=lr, seed=seed, mode=mode,
                                     mults_rf5=cm["mults_rf5"], latency_est=lat, fits=b["ok"],
                                     **{col: eff[sig] for col, sig in zip(TPR_COLS, SIGNALS)}))
                if save_models:
                    eff = evaluate(predict(model, xva), yva)
                    save_model(model, f"{run_name}-s{seed}", "score_ae",
                               dict(sizes=sizes, bits=bits), prep=rep, owner=name, metrics=eff)
        del xtr, xva
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    if res.empty:
        return res, res
    res["sel"] = [R.selection_score(dict(zip(SIGNALS, r[TPR_COLS])), ref) for _, r in res.iterrows()]
    g = res.groupby(["label", "lr", "mode"])
    summ = pd.DataFrame({
        "sel_mean": g["sel"].mean(),
        "sel_std": g["sel"].std(),
        "A4l_mean": g["tpr_A4l"].mean() * 100,
        "A4l_std": g["tpr_A4l"].std() * 100,
        "mults_rf5": g["mults_rf5"].first(),
        "latency_est": g["latency_est"].first(),
        "fits": g["fits"].first(),
        "seeds": g.size(),
    }).sort_values("sel_mean", ascending=False)
    if verbose:
        print("\nTop configurations (mean over seeds, val; sel = geometric mean TPR / lepton count):")
        print(summ.head(20).round(3).to_string())
    return res, summ


def load_model(name):
    """Rebuild a shared model, in eval mode. model.prep = its preprocessing (if saved), model.meta = its model.json."""
    _import_zoo()
    meta = json.loads((MODELS / name / "model.json").read_text(encoding="utf-8"))
    if meta["builder"] not in BUILDERS:
        raise KeyError(f"unknown builder '{meta['builder']}': add it to team/zoo/")
    model = BUILDERS[meta["builder"]](**meta["kwargs"])
    model.load_state_dict(torch.load(MODELS / name / "weights.pt", map_location="cpu"))
    model.eval()
    model.prep = prep_from_dict(meta["prep"]) if meta.get("prep") else None
    model.meta = meta
    return model


def list_models():
    import pandas as pd
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(MODELS.glob("*/model.json"))]
    return pd.DataFrame([{**{k: r.get(k) for k in ("name", "owner", "builder", "saved")}, **r.get("metrics", {})} for r in rows])


# ---------------------------------------------------------------- FPGA (the make_submission route: QONNX -> hls4ml)
def to_hls(model, x_example, reuse_factor=BUDGET["reuse_factor"], io_type="io_parallel", default_precision="fixed<16,6>",
           strategy="Latency", hls_config=None, output_dir="hls_prj"):
    """Convert exactly as common.submit.make_submission does (export QONNX, hls4ml, compile), for emulation on your laptop.
    Returns the hls4ml model: fpga_predict(hm, model, x) emulates the FPGA. Synthesis numbers come only from the instructor."""
    import os
    from common.submit import _export_onnx, convert
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "model.onnx")
    _export_onnx(model.cpu().eval(), np.asarray(x_example[:1], dtype=np.float32), path)
    s = dict(reuse_factor=int(reuse_factor), io_type=io_type, clock_period=5.0, default_precision=default_precision, strategy=strategy,
             hls_config=hls_config)
    return convert(path, "onnx", s, output_dir, compile=True)


@torch.no_grad()
def fpga_predict(hm, model, x, bs=100_000):
    """hls4ml emulation, fed inputs already on the model's input grid (avoids rounding them twice). One score per event."""
    first = model.ae[0] if isinstance(model, ScoreModel) else (model[0] if isinstance(model, nn.Sequential) else None)
    out = []
    for i in range(0, len(x), bs):
        xb = torch.as_tensor(x[i:i + bs])
        xb = first(xb) if first is not None else xb
        xb = xb.value if hasattr(xb, "value") else xb
        out.append(np.asarray(hm.predict(np.ascontiguousarray(xb.numpy(), dtype=np.float32))).reshape(len(xb), -1))
    out = np.concatenate(out)
    return out[:, 0] if out.shape[1] == 1 else out


__all__ = ["BUDGET", "DEVICE", "FPR", "SIGNALS", "ExperimentConfig", "run_experiment", "sweep", "load", "lepton_count_score", "Pow2Scale", "register_prep", "make_ae", "ScoreModel",
           "make_score_ae", "loss_weights", "prune_ae", "strip_pruning", "train", "predict", "evaluate", "cost", "check_budget", "record", "record_synthesis", "load_results", "summary",
           "plot_front", "register_builder", "save_model", "load_model", "list_models", "to_hls", "fpga_predict"]
