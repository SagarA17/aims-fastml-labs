"""Input representations: WHAT we feed the network. Owner: Waleed · part 1 · branch part1-eda-topology

A representation = any combination of four blocks, optionally followed by PCA (fitted on TRAIN only):
    raw     the 57 inputs (pT / power of two, eta / 4, phi / 4)
    counts  object counts and energies (n_e, n_mu, n_jet, MET, HT, ...)
    geo     geometry: invariant masses, transverse mass, angles, dR
    topo    topology: H1 of the directions around the beam, H0 (spanning tree) on the (eta, phi) cylinder

    rep = Representation(["raw", "geo"], pca=0.95).fit(Xtr)      # pca: None, an int (components) or a float (variance kept)
    x = rep(X)                                                     # (n, rep.dim) float32, used like any preprocessing
    save_model(..., prep=rep)  ->  load_model(...).prep is the same representation

It runs before the model (allowed by the chit: preprocessing happens outside the model). On the FPGA, raw/counts/geo are cheap
to compute in logic; topo is expensive (say so in the talk). PCA is a fixed linear map: it can be merged into the first layer.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topology"))
import geofeat as G
from teamtools import register_prep

BLOCKS = {
    "counts": ["n_e", "n_mu", "n_jet", "met", "ht", "pt_l1", "sum_pt_lep", "st"],
    "geo": ["m_l1l2", "m_ee", "m_mumu", "m_all_lep", "m_vis", "mt_l1_met", "dphi_l1_met", "dr_l1l2", "min_dr_lep_jet"],
    "topo": ["az_birth", "az_death", "az_life", "h0_total", "h0_max", "h0_min", "n_clusters_04"],
}
ENERGY = {"met", "ht", "pt_l1", "sum_pt_lep", "st", "m_l1l2", "m_ee", "m_mumu", "m_all_lep", "m_vis", "mt_l1_met"}
COL = {n: i for i, n in enumerate(G.NAMES)}
KIND = np.arange(57) % 3


def _block(name, X, F):
    if name == "raw":
        out = X.astype(np.float32).copy()
        out[:, KIND == 0] /= 256
        out[:, KIND != 0] /= 4
        return out
    cols = []
    for n in BLOCKS[name]:
        v = np.nan_to_num(F[:, COL[n]].astype(np.float32), nan=0.0, posinf=0.0)    # undefined (e.g. no 2nd lepton) -> 0
        cols.append(np.log2(1 + v) if n in ENERGY else v)                         # energies and masses on a log scale
    return np.stack(cols, 1)


class Representation:
    """Blocks -> (optional PCA) -> each column divided by the 99.9% of its non-zero |values| on train (inside the quantizer's range)."""
    name = "representation"

    def __init__(self, parts=("raw",), pca=None, mean=None, comps=None, scale=None):
        unknown = [p for p in parts if p != "raw" and p not in BLOCKS]
        if unknown:
            raise KeyError(f"unknown block(s) {unknown}: valid blocks are {sorted(BLOCKS) + ['raw']}")
        self.parts, self.pca = list(parts), pca
        self.mean = None if mean is None else np.asarray(mean, np.float32)
        self.comps = None if comps is None else np.asarray(comps, np.float32)
        self.scale = None if scale is None else np.asarray(scale, np.float32)

    def _concat(self, X, F=None):
        if F is None and any(p != "raw" for p in self.parts):
            F = G.features(X)
        return np.concatenate([_block(p, X, F) for p in self.parts], 1)

    def fit(self, X, F=None):
        Z = self._concat(X, F)
        if self.pca:
            self.mean = Z.mean(0)
            _, s, vt = np.linalg.svd(Z - self.mean, full_matrices=False)
            var = s ** 2 / (s ** 2).sum()
            k = int(self.pca) if self.pca >= 1 else int(np.searchsorted(np.cumsum(var), self.pca) + 1)
            self.comps = vt[:k].astype(np.float32)
            Z = (Z - self.mean) @ self.comps.T
        # 99.9% of the NON-ZERO values per column: a rarely filled slot has a 99.9% quantile of 0, and dividing by ~0 turned
        # its values into saturated "slot filled" flags (found in the first full run; models saved before keep their old scale)
        A = np.abs(Z)
        self.scale = np.array([np.quantile(a[a > 0], 0.999) if (a > 0).any() else 1.0 for a in A.T], dtype=np.float32)
        self.scale[self.scale <= 0] = 1.0
        return self

    def __call__(self, X, F=None):
        Z = self._concat(X, F)
        if self.comps is not None:
            Z = (Z - self.mean) @ self.comps.T
        return (Z / self.scale).astype(np.float32)

    @property
    def dim(self):
        return len(self.scale)

    @property
    def label(self):
        return "+".join(self.parts) + (f" | PCA {self.pca}" if self.pca else "")

    def to_dict(self):
        d = dict(name=self.name, parts=self.parts, pca=self.pca, scale=self.scale.tolist())
        if self.comps is not None:
            d.update(mean=self.mean.tolist(), comps=self.comps.tolist())
        return d


register_prep(Representation)


def all_combinations(blocks=("raw", "counts", "geo", "topo")):
    """Every non-empty combination of the blocks (15 for 4 blocks)."""
    return [list(c) for r in range(1, len(blocks) + 1) for c in itertools.combinations(blocks, r)]


def ae_sizes(d):
    """Autoencoder shape for an input of dimension d (same rule for every representation, so the comparison is fair)."""
    return [d, 32, 8, 32, d] if d >= 32 else [d, max(4, (3 * d) // 4), max(2, d // 4), max(4, (3 * d) // 4), d]


def selection_score(eff, ref, floor=1e-5):
    """One number per run: geometric mean over the 4 signals of TPR / TPR(lepton count). > 1 = beats counting leptons on
    average; a signal with ~0 TPR pulls it down hard, so a design must work on ALL four signals (the chit asks for that)."""
    return float(np.exp(np.mean([np.log(max(eff[s], floor) / max(ref[s], floor)) for s in ref])))
