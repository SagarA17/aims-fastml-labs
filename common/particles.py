"""Jets as lists of particles (Lab 4): the hls4ml LHC jet dataset, 30-particle version (Zenodo record 3601436).

    from common.particles import load_particles, CLASSES
    X_train, X_test, y_train, y_test, FEATURES = load_particles()
    # X: (n_jets, 30, 7) float32 = up to 30 particles per jet, 7 numbers per particle; y: class index 0..4

Labs 1-3 described each jet from the outside, with 16 summary numbers computed by physicists. Here each jet is given by its particles.
For every particle, 7 numbers (FEATURES):
    ptrel   its share of the jet's momentum          pt   its momentum (GeV)       e   its energy (GeV)     erel   its share of the jet's energy
    etarel, phirel   its position relative to the jet's centre (two coordinates)    deltaR   its distance from the jet's centre
Particles are sorted by momentum (largest first). Jets with fewer than 30 particles are padded with zeros; `mask(X)` tells real particles from padding.

The first call downloads `jets_particles.npz` (~210 MB) from the course's GitHub release and keeps it in labs/data/ (or $FASTML_DATA).
`FASTML_SYNTHETIC=1` gives random stand-in data of the same shape (for testing code only, never for results).
"""
import os, time, urllib.request
from pathlib import Path
import numpy as np

CLASSES = ["g", "q", "w", "z", "t"]
FEATURES = ["ptrel", "etarel", "phirel", "pt", "e", "erel", "deltaR"]
LOG_FEATURES = ["ptrel", "pt", "e", "erel"]      # span several orders of magnitude: standardize their logarithm
DATA_DIR = Path(os.environ.get("FASTML_DATA", Path(__file__).resolve().parent.parent / "data"))
URL = os.environ.get("FASTML_PARTICLES_URL", "https://github.com/SagarA17/aims-fastml-labs/releases/download/data-v1/jets_particles.npz")


def _valid(path):
    try:
        z = np.load(path, allow_pickle=False)
        return z["X"].ndim == 3 and z["X"].shape[1:] == (30, len(FEATURES)) and len(z["y"]) == len(z["X"])
    except Exception:
        return False


def _download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    print("Downloading the particle-level jet dataset from the course's GitHub release (~210 MB, one time)...", flush=True)
    t0 = time.time()
    urllib.request.urlretrieve(URL, tmp)
    if not _valid(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("the downloaded file does not look right: ask a tutor")
    tmp.replace(path)
    print(f"done: {path.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f} s, saved to {path}")


def _synthetic(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    n_part = rng.integers(8, 31, n)
    X = rng.normal(0, 0.08, (n, 30, len(FEATURES))).astype(np.float32)
    for i in (0, 3, 4, 5):                                         # positive quantities
        X[..., i] = np.abs(X[..., i]) * (1 + 0.3 * y[:, None]) / 3 + 1e-3
    X[..., 6] = np.hypot(X[..., 1], X[..., 2])
    X[np.arange(30)[None, :] >= n_part[:, None]] = 0.0
    return X, y.astype(np.int64)


def mask(X):
    """True where a particle is real, False for padding: shape (n_jets, n_particles)."""
    return np.abs(X).sum(-1) > 0


def load_particles(n_particles=30, test_size=0.2, seed=42, standardize=True):
    """Returns (X_train, X_test, y_train, y_test, FEATURES). `n_particles` keeps the first (most energetic) particles of each jet.
    With standardize=True, the momenta and energies (LOG_FEATURES) are replaced by their logarithm, then each feature is scaled to mean 0, std 1
    over the real particles of the training split; padding stays exactly 0. standardize=False returns the physical values."""
    if os.environ.get("FASTML_SYNTHETIC") == "1":
        X, y = _synthetic()
    else:
        path = DATA_DIR / "jets_particles.npz"
        if not _valid(path):
            _download(path)
        z = np.load(path, allow_pickle=False)
        X, y = z["X"], z["y"].astype(np.int64)
    X = X[:, :n_particles].astype(np.float32)
    idx = np.random.default_rng(seed).permutation(len(X))
    n_test = int(len(X) * test_size)
    te, tr = idx[:n_test], idx[n_test:]
    Xtr, Xte = X[tr], X[te]
    if standardize:
        for A in (Xtr, Xte):
            mk = mask(A)
            for f in LOG_FEATURES:
                i = FEATURES.index(f)
                A[..., i][mk] = np.log(A[..., i][mk])
        m = mask(Xtr)
        mu, sd = Xtr[m].mean(0), Xtr[m].std(0) + 1e-8
        for A in (Xtr, Xte):
            mk = mask(A)
            A[mk] = (A[mk] - mu) / sd
    return Xtr, Xte, y[tr], y[te], list(FEATURES)
