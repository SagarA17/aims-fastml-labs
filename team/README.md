# Team workspace: Chit 2, finding the unexpected at 40 MHz (FPGA-L1)

An unsupervised anomaly trigger on the ADC2021 dataset, deployed on a Level-1 trigger FPGA.
Organised like the hls4ml tutorial: numbered notebooks you run in order, one shared helper module, and **the data and the
models live in this repo**, so `git pull` gives everyone the same data, the latest models and all results.

Background reading: `capstone/README.md`, `capstone/chits.md` (Chit 2), `capstone/targets.md` (FPGA-L1), `capstone/fpga_bridge.ipynb`.

## Getting started (5 minutes)
```bash
git clone -b team https://github.com/WaleedAlzamil80/anomaly-triggeraims-LHC-fastml-labs.git
cd anomaly-triggeraims-LHC-fastml-labs/team
jupyter lab            # or open a notebook in VS Code; the env is aims-fastml-labs' env/environment.yml
```
**Colab:** open any `team/part*.ipynb` from GitHub in Colab and run the first cell: it clones this branch (data included) and installs the tools.

## What is where
```
team/
  part0_baseline_and_references.ipynb   run first: baseline AE + lepton-count reference → results + models
  part1_data_and_preprocessing.ipynb
  part2_budget_in_numbers.ipynb         🟥 by hand
  part3_candidate_TEMPLATE.ipynb        copy to part3_cand_<name>.ipynb, one per candidate
  part4_score_in_model_and_fpga.ipynb
  part5_compression_and_front.ipynb
  part6_final_notebook_and_talk.ipynb
  teamtools.py      load, evaluate, record, summary, plot_front, cost, save_model, load_model, list_models
  models_zoo.py     every custom architecture the team uses (so saved models can be rebuilt)
  data/adc2021/     train.npz, val.npz, test.npz: the course's fixed splits (see data/README.md)
  models/<name>/    shared trained models: weights.pt + model.json (see models/README.md)
  results/results.csv   one row per run: every result of the team, in one table
```

## The budget (chit card, Release 04)
- II ≤ **5 cycles** at 200 MHz (25 ns), latency ≤ **50 cycles** (250 ns), ≤ **1,000 DSPs**, LUTs ≤ **1.5 × the baseline's synthesized LUTs** at RF 5.
- Any architecture hls4ml converts can be synthesized; the model must output **the anomaly score itself**; preprocessing happens outside the model.
- Metric: TPR at FPR 1e-5 on **all four** signals. Baseline AE ≈ 0.1% on A→4ℓ; counting leptons 0.83%; good > 1%; state of the art ≈ 4–5%.

## Task board (write your name in the Owner column, commit, push)

| Part | Task | AI rule | Owner | Due |
|---|---|---|---|---|
| 0 | baseline + lepton-count reference on val, 3 seeds; models saved | 🟩 | | Mon |
| 1 | understand the data and the background tail; one agreed `preprocess` | 🟩 code · 🟥 conclusions | | Tue |
| 2 | the budget in numbers, by hand (checkpoint) | 🟥 | | Tue |
| 3 | ≥ 2 candidates (≥ 1 matching the data's structure), costed before training | 🟩 code · 🟥 the choice | one per candidate | Wed |
| 4 | score inside the model, hls4ml conversion, `make_submission`, synthesis log | 🟩 | | Wed + Thu |
| 5 | compression (bits, pruning, RF, width/depth) and the TPR-vs-cost front | 🟩 code · 🟥 choices | | Thu |
| 6 | final numbers on test, the graded notebook (`capstone/TEMPLATE.ipynb`), slides, Q&A prep | 🟩 · 🟥 Q&A | everyone | Fri |

Everyone presents part of the talk and answers at least one question alone: own your part well enough to explain every number in it.

## Timeline
| Day | Milestone |
|---|---|
| Mon (Day 6) | Part 0 run and pushed; owners chosen |
| Tue (Day 7) | Parts 1 and 2 done; candidates costed |
| **Wed (Day 8)** | **Checkpoint** + **synthesis round 1** (≤ 2 designs) |
| Thu (Day 9) | **Synthesis round 2** (≤ 2 designs); the front; prediction vs synthesis |
| **Fri (Day 10)** | Final notebook executed with outputs; talk |

## How we share work (no pull requests: everyone pushes to the `team` branch)
1. **Before you start:** `git pull`.
2. **Work in your own notebooks only** (notebooks merge badly). New candidate → copy the template to `part3_cand_<name>.ipynb`.
3. **Share results through the tools, not by hand:** `record(...)` (one row in `results/results.csv`) and `save_model(...)` (a folder in `models/`).
4. **Before committing:** clear outputs → `jupyter nbconvert --clear-output --inplace team/part*.ipynb`.
5. **Commit small and often:** `git add team/ && git commit -m "part3: vae candidate, 3 seeds" && git pull --rebase && git push`.
6. **Conflict in `results.csv`?** Keep both sides' rows (it is append-only). Conflict in someone else's notebook? Keep theirs.
7. **Never push to `main`** (it mirrors the course repo). Course updates: `git remote add upstream https://github.com/SagarA17/aims-fastml-labs.git`,
   then `git fetch upstream && git merge upstream/main` on `team`.

## Rules that keep the results comparable
- Choose designs on **val**; touch **test** only in part 6.
- ≥ 3 seeds per design: only ~10 background events set the 1e-5 threshold. A difference is real only if it beats ≈ 2× the larger std.
- `cost(model)` multipliers (`ceil(non-zero / RF)` per layer) are a proxy for DSPs; real DSP/LUT/latency numbers only come from C-synthesis.
- Files in git must stay under 100 MB (models: aim for < 50 MB; ours are kB). Don't edit `data/`.

## Changes on this branch vs the course repo
- `capstone/baselines/adc2021_baseline.ipynb`: the loss weights follow the batch onto the GPU (it crashed on CUDA); lower peak RAM.
- `common/compress.py`, `capstone/baselines/tools.py`: `torch.no_grad` instead of `torch.inference_mode`, which broke the QONNX export to hls4ml.
- `.gitignore`: `team/data/` and `team/models/` are tracked; `submissions/` is ignored.
- `team/`: this workspace.
