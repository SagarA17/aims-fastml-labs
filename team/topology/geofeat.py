"""Geometric and topological features of ADC2021 events.

One event = 19 object slots x (pT, eta, phi): slot 0 = MET, 1-4 electrons, 5-8 muons, 9-18 jets. Empty slot = zeros.
Geometry used here:
  * the detector surface is a cylinder: eta (along the beam) x phi (a circle around it), with distance dR = sqrt(deta^2 + dphi^2);
  * the transverse plane (phi only) is where momentum conservation lives: visible objects + MET balance there;
  * Lorentz geometry: invariant masses m^2 = (sum E)^2 - |sum p|^2 of massless objects.
Symmetries of the physics: rotations in phi (SO(2)), phi -> -phi, eta -> -eta, permutations of same-type objects.
"""
import numpy as np

PI = np.float32(np.pi)
TWO_PI = np.float32(2 * np.pi)
LEP = slice(1, 9)
JET = slice(9, 19)


def split(X):
    X = np.asarray(X, np.float32)
    return X[:, 0::3], X[:, 1::3], X[:, 2::3]          # (n, 19) each


def wrap(d):
    """Angle difference to [-pi, pi)."""
    return (d + PI) % TWO_PI - PI


def canonicalize(X):
    """Quotient out the symmetries: rotate phi so the leading lepton sits at phi = 0, mirror phi so MET has phi >= 0,
    mirror eta so the leading lepton has eta >= 0. Every event has >= 1 lepton (dataset selection)."""
    pt, eta, phi = split(X)
    n = len(pt); r = np.arange(n)
    lead = 1 + pt[:, LEP].argmax(1)
    filled = pt > 0
    phi_c = np.where(filled, wrap(phi - phi[r, lead][:, None]), 0).astype(np.float32)
    phi_c *= np.where(phi_c[:, :1] < 0, -1, 1).astype(np.float32)
    eta_c = (eta * np.where(eta[r, lead] < 0, -1, 1)[:, None]).astype(np.float32)
    return np.stack([pt, eta_c, phi_c], axis=2).reshape(n, 57)


def _pair_mass(pt1, eta1, phi1, pt2, eta2, phi2):
    m2 = 2 * pt1 * pt2 * (np.cosh(eta1 - eta2) - np.cos(phi1 - phi2))
    return np.sqrt(np.clip(m2, 0, None))


def _mass(pt, eta, phi, sel):
    """Invariant mass of the selected massless objects (float64 to avoid cancellation)."""
    pt, eta, phi = pt.astype(np.float64) * sel, eta.astype(np.float64), phi.astype(np.float64)
    px, py, pz, E = (pt * np.cos(phi)).sum(1), (pt * np.sin(phi)).sum(1), (pt * np.sinh(eta)).sum(1), (pt * np.cosh(eta)).sum(1)
    return np.sqrt(np.clip(E ** 2 - px ** 2 - py ** 2 - pz ** 2, 0, None)).astype(np.float32)


_TRIPLES = np.array([(a, b, c) for a in range(19) for b in range(a + 1, 19) for c in range(b + 1, 19)])


def azimuthal_h1(phi, filled):
    """Exact Vietoris-Rips H1 of the objects' directions on the circle (geodesic metric), all objects incl. MET.
    birth = the largest empty azimuthal wedge (the loop around the beam closes);
    death = the smallest scale at which three objects pairwise within it wind around the beam (the loop is filled).
    Returns (birth, death, lifetime); lifetime 0 when there is no H1 bar."""
    n = len(phi); r = np.arange(n)
    k = filled.sum(1)
    ang = np.sort(np.where(filled, phi, np.inf), axis=1)
    gaps = np.diff(ang, axis=1)
    gaps[~(np.arange(1, 19)[None, :] < k[:, None])] = -np.inf
    wrap_gap = TWO_PI - (ang[r, np.maximum(k - 1, 0)] - ang[:, 0])
    gmax = np.maximum(gaps.max(1), wrap_gap)
    birth = np.where(gmax <= PI, gmax, np.inf)
    death = np.full(n, np.inf, np.float32)
    for s in range(0, n, 10_000):
        A, B, C = (ang[s:s + 10_000][:, _TRIPLES[:, i]] for i in range(3))
        d1, d2 = B - A, C - B
        d3 = TWO_PI - (C - A)
        ok = (_TRIPLES[:, 2][None, :] < k[s:s + 10_000, None]) & (d1 <= PI) & (d2 <= PI) & (d3 <= PI)
        death[s:s + 10_000] = np.where(ok, np.maximum(np.maximum(d1, d2), d3), np.inf).min(1)
    has = np.isfinite(birth) & np.isfinite(death) & (death > birth)        # two antipodal objects: birth = pi but no loop
    life = np.where(has, death - birth, 0).astype(np.float32)
    return gmax.astype(np.float32), np.where(has, death, np.nan).astype(np.float32), life


def h0_mst(eta, phi, vis):
    """Vietoris-Rips H0 of the visible objects on the (eta, phi) cylinder with dR: all bars are born at 0 and the finite
    deaths are the edge lengths of a minimum spanning tree (Prim's algorithm, vectorised over events). (n, 17), NaN-padded."""
    n = len(eta); r = np.arange(n)
    D = np.sqrt((eta[:, :, None] - eta[:, None, :]) ** 2 + wrap(phi[:, :, None] - phi[:, None, :]) ** 2).astype(np.float32)
    D[~(vis[:, :, None] & vis[:, None, :])] = np.inf
    start = vis.argmax(1)
    in_tree = np.zeros(vis.shape, bool); in_tree[r, start] = True
    best = D[r, start, :].copy(); best[in_tree] = np.inf
    edges = np.full((n, vis.shape[1] - 1), np.nan, np.float32)
    for it in range(vis.shape[1] - 1):
        j = best.argmin(1); w = best[r, j]; ok = np.isfinite(w)
        edges[ok, it] = w[ok]
        in_tree[r[ok], j[ok]] = True
        best = np.where(ok[:, None], np.minimum(best, D[r, j, :]), best)
        best[in_tree] = np.inf
    return edges


NAMES = ["n_e", "n_mu", "n_jet", "met", "ht", "pt_l1", "sum_pt_lep", "st",                      # counts and energies (baseline B)
         "m_l1l2", "m_ee", "m_mumu", "m_all_lep", "m_vis", "mt_l1_met", "dphi_l1_met", "dr_l1l2", "min_dr_lep_jet",   # geometry
         "az_birth", "az_death", "az_life", "h0_total", "h0_max", "h0_min", "n_clusters_04"]           # topology


def features(X, chunk=50_000):
    """All features for every event, as a (n, len(NAMES)) float32 array (NaN where undefined)."""
    out = []
    for s in range(0, len(X), chunk):
        pt, eta, phi = split(X[s:s + chunk]); n = len(pt); r = np.arange(n)
        filled = pt > 0
        n_e, n_mu, n_jet = filled[:, 1:5].sum(1), filled[:, 5:9].sum(1), filled[:, JET].sum(1)
        n_lep = n_e + n_mu
        o = np.argsort(-pt[:, LEP], axis=1)
        lpt, leta, lphi = pt[:, LEP][r[:, None], o], eta[:, LEP][r[:, None], o], phi[:, LEP][r[:, None], o]
        nan = np.float32(np.nan)
        m_l1l2 = np.where(n_lep >= 2, _pair_mass(lpt[:, 0], leta[:, 0], lphi[:, 0], lpt[:, 1], leta[:, 1], lphi[:, 1]), nan)
        m_ee = np.where(n_e >= 2, _pair_mass(pt[:, 1], eta[:, 1], phi[:, 1], pt[:, 2], eta[:, 2], phi[:, 2]), nan)
        m_mm = np.where(n_mu >= 2, _pair_mass(pt[:, 5], eta[:, 5], phi[:, 5], pt[:, 6], eta[:, 6], phi[:, 6]), nan)
        lep_sel = np.zeros_like(filled); lep_sel[:, LEP] = filled[:, LEP]
        vis_sel = filled.copy(); vis_sel[:, 0] = False
        m_all_lep = np.where(n_lep >= 2, _mass(pt, eta, phi, lep_sel), nan)
        m_vis = np.where(vis_sel.sum(1) >= 2, _mass(pt, eta, phi, vis_sel), nan)
        dphi = np.abs(wrap(lphi[:, 0] - phi[:, 0]))
        mt = np.sqrt(np.clip(2 * lpt[:, 0] * pt[:, 0] * (1 - np.cos(lphi[:, 0] - phi[:, 0])), 0, None))
        dr12 = np.where(n_lep >= 2, np.sqrt((leta[:, 0] - leta[:, 1]) ** 2 + wrap(lphi[:, 0] - lphi[:, 1]) ** 2), nan)
        dr_lj = np.sqrt((eta[:, LEP, None] - eta[:, None, JET]) ** 2 + wrap(phi[:, LEP, None] - phi[:, None, JET]) ** 2)
        dr_lj[~(filled[:, LEP, None] & filled[:, None, JET])] = np.inf
        min_dr = dr_lj.min((1, 2)); min_dr[~np.isfinite(min_dr)] = nan
        az_b, az_d, az_l = azimuthal_h1(phi, filled)
        E = h0_mst(eta[:, 1:], phi[:, 1:], filled[:, 1:])
        has = np.isfinite(E).any(1)
        h0_total = np.nansum(E, 1)
        h0_max = np.where(has, np.nanmax(np.where(np.isfinite(E), E, -np.inf), 1), 0)
        h0_min = np.where(has, np.nanmin(np.where(np.isfinite(E), E, np.inf), 1), nan)
        ncl = 1 + (np.nan_to_num(E, nan=0) > 0.4).sum(1)
        cols = [n_e, n_mu, n_jet, pt[:, 0], pt[:, JET].sum(1), lpt[:, 0], pt[:, LEP].sum(1), pt.sum(1),
                m_l1l2, m_ee, m_mm, m_all_lep, m_vis, mt, dphi, dr12, min_dr,
                az_b, az_d, az_l, h0_total, h0_max, h0_min, ncl]
        out.append(np.stack([np.asarray(c, np.float32) for c in cols], 1))
    return np.concatenate(out)
