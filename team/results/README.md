# results

- `part<N>.csv` (and `part3_<name>.csv`): one row per run, written by `record(...)`. One file per notebook, so branches never conflict.
- `synthesis.csv`: the instructor's synthesis numbers, written by `record_synthesis(...)`.
- Read everything: `summary()` (mean ± std over seeds), `plot_front()`, `load_results()`.
