# data (read-only)

The course's ADC2021 dataset with its fixed splits: `load("train" | "val" | "test")`.

| File | Contents | Size |
|---|---|---|
| `adc2021/train.npz` | `X` (2,000,000 × 57), background only | 63 MB |
| `adc2021/val.npz` | `X` (1,924,033 × 57), `y` (0 = background, 1–4 = signals) | 92 MB |
| `adc2021/test.npz` | `X` (1,924,035 × 57), `y` | 92 MB |

Identical to `capstone.data.adc2021.load`, split into three files (GitHub's limit is 100 MB per file). Don't edit them.
Licence CC BY 4.0: Govorkova et al., Sci. Data 9, 118 (2022).
