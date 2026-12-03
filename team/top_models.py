"""Top models across the whole shared zoo -- every results/part*.csv, every part.

    from top_models import top_models, show, load_top

    top = top_models(n=5)                    # rank by `sel` lower bound (stable, all 4 signals)
    show(top)
    models = load_top(top)                   # actually load the weights + preprocessing

Ranking rule: the team's `sel` (geometric mean of TPR / lepton-count TPR over the four signals)
ranked on its lower bound `sel - sel_std`, so a single lucky seed cannot win -- its std grows
with the spike. Use by="A4l_lcb" to rank on A->4l alone, or by="sel" to ignore stability.

Only `mean` and `quartic` exist inside an exported network (ScoreModel / QuarticScore). The other
readouts (max, top5, per_object) are computed offline in _score_variants() and are NOT in the graph:
exportable_only=True restricts the ranking to designs you can submit unchanged.
"""
import os, glob
import numpy as np
import pandas as pd

TPRS = ["tpr_A4l", "tpr_LQbtau", "tpr_h0tautau", "tpr_hpmtaunu"]
MODES = ("mean", "max", "top5", "quartic", "per_object")
EXPORTABLE = {"mean", "quartic"}


def _read_all(folder):
    """Every run log (part*.csv). Hand-made *_summary / *_summ tables are skipped: no split/seed columns."""
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "part*.csv"))):
        df = pd.read_csv(f)
        if not {"name", "seed", "split"} <= set(df.columns):
            continue
        df["source"] = os.path.basename(f)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def top_models(folder="results", models_dir="models", n=5, exportable_only=False,
               min_seeds=2, min_a4l=1.0, by="sel_lcb", verbose=True):
    allr = _read_all(folder)
    if allr.empty:
        raise FileNotFoundError(f"no part*.csv with name/seed/split under {folder}")
    df = allr[allr["split"] == "val"].copy()
    df = df.dropna(subset=["tpr_A4l"]).drop_duplicates(subset=["name", "seed"], keep="last")

    # readout = name suffix; an unsuffixed name used the default (in-graph) mean head
    df["mode"] = df["name"].str.extract(r"-(mean|max|top5|quartic|per_object)$")[0].fillna("mean")
    df["design"] = df["name"].str.replace(r"-(mean|max|top5|quartic|per_object)$", "", regex=True)

    # reference: the lepton-count baseline every part records (part0.csv)
    lc = allr[allr["name"] == "lepton-count"]
    ref = {c: float(lc.iloc[0][c]) for c in TPRS}
    df["sel"] = np.exp(np.mean([np.log(np.maximum(df[c].astype(float), 1e-5) / max(ref[c], 1e-5))
                                for c in TPRS], axis=0))

    g = df.groupby(["design", "mode"])
    agg = pd.DataFrame({
        "A4l": g["tpr_A4l"].mean() * 100,
        "A4l_std": g["tpr_A4l"].std() * 100,
        "sel": g["sel"].mean(),
        "sel_std": g["sel"].std(),
        "mults_rf5": g["mults_rf5"].first(),
        "seeds": g.size(),
    }).reset_index()
    agg["sel_lcb"] = agg["sel"] - agg["sel_std"].fillna(0)
    agg["A4l_lcb"] = agg["A4l"] - agg["A4l_std"].fillna(0)

    keep = (agg["seeds"] >= min_seeds) & (agg["A4l"] >= min_a4l)
    dropped = agg[~keep]
    agg = agg[keep].copy()
    if exportable_only:
        agg = agg[agg["mode"].isin(EXPORTABLE)]

    def median_seed(design, mode):
        s = df[(df["design"] == design) & (df["mode"] == mode)].sort_values("tpr_A4l")
        return int(s.iloc[(len(s) - 1) // 2]["seed"])

    agg["seed"] = [median_seed(d, m) for d, m in zip(agg["design"], agg["mode"])]
    agg["model"] = agg["design"] + "-s" + agg["seed"].astype(str)
    agg["saved"] = [os.path.isdir(os.path.join(models_dir, m)) for m in agg["model"]]
    agg["exportable"] = agg["mode"].isin(EXPORTABLE)

    top = agg.sort_values(by, ascending=False).head(n)
    top.insert(0, "rank", range(1, len(top) + 1))
    cols = ["rank", "design", "mode", "A4l", "A4l_std", "sel", "sel_std", "sel_lcb",
            "mults_rf5", "seeds", "seed", "model", "saved", "exportable"]
    top = top[cols].round({"A4l": 3, "A4l_std": 3, "sel": 3, "sel_std": 3, "sel_lcb": 3})

    if verbose:
        print(f"{len(df)} val runs from {df['source'].nunique()} part file(s): "
              f"{len(agg)} designs kept, {len(dropped)} dropped "
              f"(<{min_seeds} seeds, or A->4l < {min_a4l}%)")
        if len(dropped):
            print("  dropped: " + ", ".join(f"{r.design}/{r.mode}" for r in dropped.itertuples()))
    return top.reset_index(drop=True)


def show(top):
    for _, r in top.iterrows():
        tag = "" if r["exportable"] else f"  [offline-only {r['mode']}]"
        mults = "  ?" if pd.isna(r["mults_rf5"]) else f"{int(r['mults_rf5']):3d}"
        print(f"{r['rank']}. {r['design']:34s} {r['mode']:10s} "
              f"A->4l {r['A4l']:5.2f} +- {r['A4l_std']:4.2f}%  sel {r['sel']:.2f} (lcb {r['sel_lcb']:.2f})  "
              f"{mults} mults  {r['model']}{'' if r['saved'] else '  (not saved)'}{tag}")


def load_top(top, budget=True):
    """Load the rows of top_models() for real -> list of (row, model). Uses each model's own prep width."""
    import teamtools as T
    out = []
    for _, r in top.iterrows():
        if not r["saved"]:
            print(f"skip {r['model']}: no folder in team/models")
            continue
        model = T.load_model(r["model"])
        dim = model.prep.dim if getattr(model, "prep", None) is not None else 57
        info = dict(model=r["model"], mode=r["mode"], input_dim=dim)
        if budget:
            c = T.cost(model, input_shape=(dim,))
            info.update(mults_rf5=c["mults_rf5"], params=c["params"])
            info["fits"] = T.check_budget(model, input_shape=(dim,), verbose=False)["ok"]
        print(f"loaded {r['model']:34s} dim {dim:3d}  " +
              (f"{info['mults_rf5']:4d} mults  fits={info['fits']}" if budget else ""))
        out.append((info, model))
    return out


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("\n=== top 5 overall (any readout) ===")
    show(top_models(n=5))
    print("\n=== top 5 that export unchanged (mean / quartic) ===")
    show(top_models(n=5, exportable_only=True))
    print("\n=== top 5 by A->4l alone (for comparison) ===")
    show(top_models(n=5, by="A4l_lcb"))
