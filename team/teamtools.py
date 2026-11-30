"""Shared team tooling for Chit 2 (ADC2021 anomaly trigger, FPGA-L1). Plumbing only: no model choices live here.

Use it from any notebook in team/ (the first cell of every notebook does this):

    from teamtools import *
    X, y = load("val")                                  # the data, from team/data/ (in the repo, no download)
    eff = evaluate(score_val, y_val)                    # {signal: TPR at FPR 1e-5}
    record("my-ae-6bit", task="T3", seed=0, eff=eff, cost=cost(model))
    save_model(model, "my-ae-6bit-s0", builder="qat_mlp", kwargs=dict(cfg=..., sizes=...), metrics=eff)
    model = load_model("my-ae-6bit-s0")                 # anyone can reload it after `git pull`
    summary(); plot_front()

Rules this file enforces for everybody, so results stay comparable:
  * choose designs on VAL (`split="val"`); report final numbers on TEST once, at the end (T6);
  * every run is one row in results/results.csv (name, task, seed, the 4 TPRs, cost); never copy numbers by hand;
  * compare designs over >= 3 seeds: at FPR 1e-5 only ~10 background events set the threshold.
"""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                  # team/
ROOT = HERE.parent                                      # the repo root: common/, capstone/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capstone.data.adc2021 import FPR, SIGNALS, efficiency_at_fpr

DATA = HERE / "data" / "adc2021"                        # train.npz (X), val.npz (X, y), test.npz (X, y): the course's fixed splits
MODELS = HERE / "models"                                # one folder per saved model: weights.pt + model.json
RESULTS = HERE / "results" / "results.csv"


def load(split="train", max_items=None):
    """(X, y) for "train" / "val" / "test", read from team/data/ (committed in the repo). The same arrays and splits as
    capstone.data.adc2021.load (checked identical); y is None for train. Falls back to the course loader if the file is missing.
    max_items keeps a prefix (fine for train; for val/test it makes the 1e-5 threshold noisy: score on the full split)."""
    path = DATA / f"{split}.npz"
    if not path.exists():
        from capstone.data.adc2021 import load as course_load
        return course_load(split, max_items)
    with np.load(path) as z:
        X = z["X"][:max_items] if max_items else z["X"]
        y = None if split == "train" else (z["y"][:max_items] if max_items else z["y"]).astype(np.int64)
    return np.ascontiguousarray(X), y


# ---------- sharing models through the repo ----------
def _builders():
    from common.compress import mlp, qat_mlp
    return dict(mlp=mlp, qat_mlp=qat_mlp)


BUILDERS = {}                                            # your own builders: register_builder("my_vae", make_vae)


def register_builder(name, fn):
    """Make a model class/function rebuildable by name: fn(**kwargs) -> nn.Module. Put the function in team/models_zoo.py so everyone has it."""
    BUILDERS[name] = fn


def save_model(model, name, builder, kwargs, owner="", metrics=None, preprocess="", notes=""):
    """Save team/models/<name>/weights.pt (state_dict) + model.json (how to rebuild it, and its numbers). Small: commit and push it.
    builder: "qat_mlp", "mlp", or a name given to register_builder; kwargs: the arguments that rebuild the same architecture."""
    import torch
    d = MODELS / name
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "weights.pt")
    meta = dict(name=name, builder=builder, kwargs=kwargs, owner=owner, preprocess=preprocess, notes=notes,
                metrics={k: float(v) for k, v in (metrics or {}).items()}, saved=time.strftime("%Y-%m-%d %H:%M"))
    (d / "model.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    size = (d / "weights.pt").stat().st_size
    print(f"saved {os.path.relpath(d, ROOT)} ({size / 1e3:.0f} kB)" + ("  ⚠ over 50 MB: too big for the repo" if size > 50e6 else ""))
    return d


def load_model(name):
    """Rebuild a model saved with save_model (from team/models/<name>/), in eval mode."""
    import torch
    meta = json.loads((MODELS / name / "model.json").read_text())
    fn = {**_builders(), **BUILDERS}.get(meta["builder"])
    if fn is None:
        raise KeyError(f"builder '{meta['builder']}' unknown: import/register it first (team/models_zoo.py)")
    kw = dict(meta["kwargs"])
    if "cfg" in kw:                                       # json turns tuples into lists
        kw["cfg"] = [tuple(c) for c in kw["cfg"]]
    if "sizes" in kw:
        kw["sizes"] = tuple(kw["sizes"])
    model = fn(**kw)
    model.load_state_dict(torch.load(MODELS / name / "weights.pt", map_location="cpu"))
    return model.eval()


def list_models():
    """Table of the shared models: name, owner, builder, metrics."""
    import pandas as pd
    rows = [json.loads(p.read_text()) for p in sorted(MODELS.glob("*/model.json"))]
    return pd.DataFrame([{**{k: r.get(k) for k in ("name", "owner", "builder", "saved", "notes")}, **r.get("metrics", {})} for r in rows])
TPR_COLS = ["tpr_A4l", "tpr_LQbtau", "tpr_h0tautau", "tpr_hpmtaunu"]          # same order as SIGNALS
COST_COLS = ["params", "macs", "nonzero_weights", "mults_rf1", "mults_rf5"]
COLUMNS = ["time", "name", "task", "split", "seed"] + TPR_COLS + COST_COLS + ["notes"]

# The chit card (capstone/chits.md). LUT limit: 1.5 x the baseline's synthesized LUTs (number given by the instructor).
BUDGET = dict(ii_cycles=5, latency_cycles=50, dsps=1000, clock_mhz=200, reuse_factor=5, fpr=FPR)


def evaluate(score, y, fpr=FPR):
    """TPR per signal at the given background FPR. `score`: higher = more anomalous, one value per event."""
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    if len(score) != len(y):
        raise ValueError(f"{len(score)} scores for {len(y)} events")
    return efficiency_at_fpr(score, y, fpr)


def lepton_count_score(X_raw):
    """The no-ML reference from the baseline: number of leptons, ties broken by their total pT. X_raw = UNSCALED inputs."""
    pt = np.asarray(X_raw)[:, 0::3]
    return (pt[:, 1:9] > 0).sum(1) + 1e-3 * pt[:, 1:9].sum(1)


def _linear_like(model):
    import torch.nn as nn
    out = []
    for m in model.modules():
        w = getattr(m, "weight", None)
        if w is not None and w.dim() >= 2 and (isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)) or "Quant" in type(m).__name__):
            out.append(m)
    return out


def cost(model, input_shape=(57,), rfs=(1, 5)):
    """Counted cost, before any synthesis: params and MACs (common.budget.profile), non-zero weights,
    and multipliers per reuse factor (per layer: ceil(non-zero weights / RF), the same rule as hls4ml's dense_summary).
    Multipliers are a proxy for DSPs: below ~10 bits synthesis may build them in LUTs instead. Real numbers come from C-synthesis."""
    import torch
    from common.budget import profile
    p = profile(model, input_shape)
    nz = []
    for m in _linear_like(model):
        w = m.weight
        if hasattr(m, "quant_weight"):                    # Brevitas: count weights that are non-zero AFTER quantization
            try:
                with torch.no_grad():
                    qw = m.quant_weight()
                w = qw.value if hasattr(qw, "value") else qw
            except Exception:
                pass
        nz.append(int((w.detach() != 0).sum()))
    out = dict(params=p["params"], macs=p["macs"], nonzero_weights=sum(nz))
    for rf in rfs:
        out[f"mults_rf{rf}"] = sum(math.ceil(n / rf) for n in nz)
    return out


def record(name, task, seed, eff, cost=None, split="val", notes=""):
    """Append one run to results/results.csv. `eff` = evaluate(...). `task` = the task id from README.md (e.g. "T3")."""
    if split == "test" and task != "T6":
        print("warning: test-split numbers belong to the final report (T6). Choose designs on val.")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new = not RESULTS.exists() or RESULTS.stat().st_size == 0
    row = dict(time=time.strftime("%Y-%m-%d %H:%M"), name=name, task=task, split=split, seed=seed, notes=notes)
    row.update({c: round(float(eff[s]), 6) for c, s in zip(TPR_COLS, SIGNALS)})
    row.update({c: (cost or {}).get(c, "") for c in COST_COLS})
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"recorded {name} (seed {seed}, {split}): " + ", ".join(f"{s} {100 * eff[s]:.3f}%" for s in SIGNALS))


def load_results(split="val"):
    import pandas as pd
    if not RESULTS.exists() or RESULTS.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(RESULTS)
    return df[df["split"] == split] if split else df


def summary(split="val"):
    """Mean ± std over seeds, one row per design name, TPRs in %. A difference is real only if it beats ~2x the larger std."""
    df = load_results(split)
    if df.empty:
        print("no results yet"); return df
    g = df.groupby("name")
    out = g[TPR_COLS].mean().mul(100).round(3)
    for c in TPR_COLS:
        out[c + "_std"] = g[c].std().mul(100).round(3)
    out["seeds"] = g.size()
    for c in ["mults_rf5", "macs"]:
        out[c] = g[c].first()
    return out.sort_values("tpr_A4l", ascending=False)


def plot_front(split="val", cost_col="mults_rf5", ax=None):
    """TPR (all 4 signals) vs. cost, mean ± std over seeds, with the DSP budget as a vertical line (multipliers are a DSP proxy)."""
    import matplotlib.pyplot as plt
    s = summary(split)
    if len(s) == 0:
        return None
    if ax is None:
        _, ax = plt.subplots(1, 4, figsize=(18, 4), sharex=True)
    for a, c, sig in zip(ax, TPR_COLS, SIGNALS):
        a.errorbar(s[cost_col], s[c], yerr=s[c + "_std"].fillna(0), fmt="o", capsize=3)
        for n, row in s.iterrows():
            a.annotate(n, (row[cost_col], row[c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        a.axvline(BUDGET["dsps"], ls="--", c="r", lw=1, label=f"{BUDGET['dsps']} DSP budget")
        a.set_xscale("log"); a.set_title(sig); a.set_xlabel(cost_col); a.grid(alpha=0.3)
    ax[0].set_ylabel(f"TPR at FPR {FPR:g} [%]"); ax[0].legend(fontsize=7)
    plt.tight_layout()
    return ax


__all__ = ["BUDGET", "FPR", "SIGNALS", "load", "save_model", "load_model", "list_models", "register_builder", "evaluate", "lepton_count_score", "cost", "record", "load_results", "summary", "plot_front", "RESULTS"]
