# topology

`geofeat.py`: 24 features per event: counts and energies, geometry (invariant masses, m_T, angles, ΔR), and topology
(H0 = minimum spanning tree in ΔR; closed-form H1 of the directions around the beam).

    import geofeat as G
    F = G.features(X_raw)        # (n, 24), columns = G.NAMES

All plots and numbers are produced by `part1_data.ipynb` (val split; test untouched).
