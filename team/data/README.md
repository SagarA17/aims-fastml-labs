# Shared data

`adc2021/` holds the course's ADC2021 dataset with its **fixed splits**, so nobody has to download it:

| File | Contents | Size |
|---|---|---|
| `train.npz` | `X` (2,000,000 × 57), background only, no labels | 63 MB |
| `val.npz` | `X` (1,924,033 × 57), `y` (0 = background, 1–4 = signal) | 92 MB |
| `test.npz` | `X` (1,924,035 × 57), `y` | 92 MB |

Read it with `teamtools.load("train" | "val" | "test", max_items=None)`. These are the same arrays as `capstone.data.adc2021.load`
(checked identical), split into three files because GitHub refuses files over 100 MB.

Rules: don't edit these files (everyone's results depend on them). Derived data (e.g. a preprocessed copy) is cheap to recompute:
put the code in `teamtools.py` rather than committing new large files. Any new file here must stay under ~90 MB.
Licence: CC BY 4.0, Govorkova et al., Sci. Data 9, 118 (2022), Zenodo records listed in `capstone/data/adc2021.py`.
