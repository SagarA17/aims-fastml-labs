# Team workspace · Chit 2: anomaly trigger on an FPGA

Unsupervised anomaly detection on LHC collisions (ADC2021), deployed as an FPGA design.
**PyTorch + Brevitas → QONNX → hls4ml**, as in the hls4ml-tutorial.

**Start here:** read [WORKFLOW.md](WORKFLOW.md) (branches, review, where things go), then open `part0_baseline.ipynb`.

## The budget (chit card)
- II ≤ **5 cycles** at 200 MHz · latency ≤ **50 cycles** · ≤ **1,000 DSPs** · LUTs ≤ **1.5 × baseline** (RF 5)
- The model outputs **the anomaly score itself**; preprocessing happens before it.
- Metric: TPR at FPR 1e-5 on **all 4 signals**. Good: > 1% on A→4ℓ · state of the art: 4–5%.
- To beat (part 0, val, A→4ℓ): lepton count (no ML) **0.84%** · baseline autoencoder **0.09 ± 0.02%** (3 seeds, 820 multipliers at RF 5).

## Notebooks

| Part | Notebook | Goal | Owner |
|---|---|---|---|
| 0 | `part0_baseline` | baseline + lepton count (3 seeds) | |
| 1 | `part1_data` | EDA, topology, choosing the input representation | Waleed |
| 2 | `part2_budget` | the budget in numbers (🟥 by hand) | Uriel |
| 3 | `part3_<name>` | one candidate each (copy the template) | |
| 4 | `part4_fpga` | convert, emulate, submit, log synthesis | |
| 5 | `part5_compression` | bits, pruning, the front | |
| 6 | `part6_final` | test numbers, graded notebook, talk | everyone |

**Dates:** Wed: checkpoint + synthesis round 1 · Thu: round 2 · Fri: notebook + talk.

## Starter code (`teamtools.py`)

```python
from teamtools import *
Xtr, _ = load("train", 500_000); Xva, yva = load("val")
prep = Pow2Scale().fit(Xtr); xtr, xva = prep(Xtr), prep(Xva)
model = make_score_ae([57, 32, 8, 32, 57], bits=8, weights=loss_weights(xtr))   # AE + score in one model
train(model, xtr, epochs=10)
eff = evaluate(predict(model, xva), yva)          # TPR per signal at FPR 1e-5
record("my-ae", part="3_my-ae", seed=0, eff=eff, cost=cost(model))
save_model(model, "my-ae-s0", "score_ae", dict(sizes=[57, 32, 8, 32, 57], bits=8), prep=prep)
hm = to_hls(model, xva[:1]); e = fpga_predict(hm, model, xva)   # the FPGA's output, emulated
```

Checked: `make_score_ae` models (also pruned ones) convert with hls4ml on the `make_submission` route, and the emulation matches PyTorch (max difference 7e-9).
