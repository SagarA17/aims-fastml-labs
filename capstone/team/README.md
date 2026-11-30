# Team workspace: Chit 2, finding the unexpected at 40 MHz (FPGA-L1)

An unsupervised anomaly trigger on the ADC2021 dataset, deployed on a Level-1 trigger FPGA.
Read first: `capstone/README.md`, `capstone/chits.md` (Chit 2), `capstone/targets.md` (FPGA-L1), `capstone/fpga_bridge.ipynb`.

## The budget (chit card, Release 04)
- II ≤ **5 cycles** at 200 MHz (one bunch crossing, 25 ns), latency ≤ **50 cycles** (250 ns), ≤ **1,000 DSPs**,
  LUTs ≤ **1.5 × the baseline's synthesized LUTs** at reuse factor 5 (the number comes from the instructor).
- **New in Release 04:** any architecture that hls4ml converts can be synthesized (not only `qat_mlp`), and the model must output
  **the anomaly score itself**, computed inside the model. Preprocessing (scaling) happens outside the model.
- **Metric:** TPR at FPR 1e-5 on **all four** signals (A→4ℓ, LQ→bτ, h⁰→ττ, h±→τν). The baseline AE reaches ≈ 0.1% on A→4ℓ;
  counting leptons (no ML) reaches 0.83%; above 1% is good; the state of the art is ≈ 4–5%.

## Task board (put your name in the Owner column)

| Task | Notebook | What | AI rule | Owner | Due |
|---|---|---|---|---|---|
| T0 | `T0_baseline_and_references.ipynb` | baseline AE + lepton-count reference on val, 3 seeds, into `results.csv` | 🟩 | | Mon |
| T1 | `T1_data_and_preprocessing.ipynb` | understand the data and the background tail; agree on one `preprocess` | 🟩 code · 🟥 conclusions | | Tue |
| T2 | `T2_budget_in_numbers.ipynb` | the budget in numbers, by hand (checkpoint) | 🟥 | | Tue |
| T3 | `T3_candidate_TEMPLATE.ipynb` → one copy per candidate | ≥ 2 candidates on top of the baseline, ≥ 1 matching the data's structure; costed **before** training | 🟩 code · 🟥 the choice | one per candidate | Wed |
| T4 | `T4_score_in_model_and_fpga.ipynb` | score inside the model, hls4ml conversion, `make_submission`, the synthesis log | 🟩 | | Wed + Thu |
| T5 | `T5_compression_and_front.ipynb` | QAT bits, pruning, RF, width/depth; the TPR-vs-cost front | 🟩 code · 🟥 choices | | Thu |
| T6 | `T6_final_notebook_and_talk.ipynb` | final numbers on **test**, the graded notebook (from `capstone/TEMPLATE.ipynb`), slides, Q&A prep | 🟩 · 🟥 Q&A | everyone | Fri |

Everyone presents a part of the talk and answers at least one question alone: own your task well enough to explain every number in it.

## Timeline
| Day | Milestone |
|---|---|
| Mon (Day 6) | T0 done; owners chosen; everyone can run the baseline |
| Tue (Day 7) | T1 preprocessing agreed; T2 budget done; T3 candidates costed |
| **Wed (Day 8)** | **Checkpoint**: budget + baseline + ≥ 2 candidates with predicted fit. **Synthesis round 1** (≤ 2 designs, T4) |
| Thu (Day 9) | **Synthesis round 2** (≤ 2 designs); front (T5); prediction vs synthesis |
| **Fri (Day 10)** | Final notebook executed with outputs; talk |

## Shared tool: `teamtools.py`
```python
import sys; sys.path[:0] = ["../..", "."]
from teamtools import *
eff = evaluate(score_val, y_val)                       # {signal: TPR at FPR 1e-5}
record("ae-6bit-wide", task="T3", seed=0, eff=eff, cost=cost(model))
summary()                                              # mean ± std over seeds
plot_front()                                           # TPR vs multipliers at RF 5, with the DSP budget line
```
- `cost(model)`: params, MACs, non-zero weights, and multipliers at RF 1 and RF 5 (`ceil(non-zero / RF)` per layer, the hls4ml rule).
  Multipliers are a proxy for DSPs; real DSP/LUT/latency numbers only come from the instructor's C-synthesis.
- Every run goes to `results/results.csv`. Choose designs on **val**; touch **test** only in T6.
- Compare with ≥ 3 seeds: only ~10 background events set the 1e-5 threshold. A difference is real only if it beats ≈ 2× the larger std.

## How we work in git
- `main` stays equal to the course repo. Work on branches: `git checkout -b <task>-<name>` (e.g. `t3-vae-ali`), then open a pull request into `team-scaffold`.
- **One person per notebook** (notebooks merge badly). For a new candidate, copy the T3 template to `T3_cand_<shortname>.ipynb`.
- **Clear outputs before committing:** `jupyter nbconvert --clear-output --inplace capstone/team/*.ipynb`.
- **`results.csv` is the exception:** everyone appends to it; on a merge conflict keep both sides' rows.
- No data, models or submission zips in git: `.gitignore` covers `data/`, `*.pt`, `*.npz`, `my_models/`, `hls_prj*/` and `submissions/`.
- Get the course updates: `git remote add upstream https://github.com/SagarA17/aims-fastml-labs.git`, then `git fetch upstream && git merge upstream/main`.

## Running locally or on Colab
The data (~0.25 GB) downloads on first use into `data/` (or `$FASTML_DATA`). Loading all splits takes several GB of RAM: on a small laptop, load
train with `max_items=` and free arrays you no longer need (see the fixes in `capstone/baselines/adc2021_baseline.ipynb`).

## Changes on this branch vs the course repo
- `capstone/baselines/adc2021_baseline.ipynb`: the loss weights follow the batch onto the GPU (it crashed on CUDA), and lower peak RAM (chunked scoring, freed arrays).
- `common/compress.py`, `capstone/baselines/tools.py`: `torch.no_grad` instead of `torch.inference_mode` for inference, which otherwise breaks the QONNX export used by hls4ml.
- `capstone/team/`: this workspace.
