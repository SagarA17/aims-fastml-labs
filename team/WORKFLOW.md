# How we work together

## 1. Tools: PyTorch, like the hls4ml-tutorial

We use **PyTorch + Brevitas → QONNX → hls4ml**, the PyTorch route of the [hls4ml-tutorial](https://github.com/fastmachinelearning/hls4ml-tutorial).
Waleed has run all of its PyTorch notebooks, from training to the FPGA. If hls4ml is new to you, read these first:

| Tutorial notebook | What it shows | Our notebook |
|---|---|---|
| `1_getting_started/1b_train_pytorch.ipynb` | train a PyTorch model | part0, part3 |
| `1_getting_started/1c_hls4ml_synth.ipynb` | PyTorch → hls4ml → emulate → synthesize | part4 |
| `2_quantization/2b_brevitas.ipynb` | quantize with Brevitas → QONNX → hls4ml (**our route**) | part3, part4, part5 |
| `3_advanced_config/3a_reuse_factor.ipynb` | reuse factor: resources vs latency | part4, part5 |

You don't need to copy their code: everything is in `teamtools.py` (`make_score_ae`, `train`, `to_hls`, `fpga_predict`).

## 2. One-time setup

```bash
git clone -b team https://github.com/WaleedAlzamil80/anomaly-triggeraims-LHC-fastml-labs.git
cd anomaly-triggeraims-LHC-fastml-labs/team
```
Python environment: the course one (`env/environment.yml`: torch, brevitas, hls4ml 1.3.0, qonnx).
**Colab:** open your notebook from GitHub, set `BRANCH` in its first cell, run it (it clones the repo and installs the tools).

## 3. One branch per notebook

| Notebook | Branch | Writes |
|---|---|---|
| `part0_baseline` | `part0-baseline` | `results/part0.csv`, `models/baseline-*` |
| `part1_data` | `part1-eda-topology` | `results/part1.csv`, `zoo/representations.py` |
| `part2_budget` | `part2-budget` | the notebook only |
| `part3_<name>` (copy of `part3_TEMPLATE`, one per candidate) | `part3-<name>` | `results/part3_<name>.csv`, `models/<name>-s*` |
| `part4_fpga` | `part4-fpga` | `results/synthesis.csv` |
| `part5_compression` | `part5-compression` | `results/part5.csv`, `models/*` |
| `part6_final` | `part6-final` | `results/part6.csv` |
| changes to `teamtools.py` | `tools-<what>` | `teamtools.py` |

- **`team`** = reviewed work only. Nobody commits to `team` directly.
- **`main`** = the course repo. Never touch it.

## 4. Daily loop

```bash
git checkout team && git pull                    # get the reviewed work
git checkout -b part3-vae                        # first time only; later: git checkout part3-vae && git merge team
# ... work in YOUR notebook only ...
jupyter nbconvert --clear-output --inplace part3_vae.ipynb
git add . && git commit -m "part3-vae: 3 seeds, A->4l 0.9%"
git push -u origin part3-vae
```

## 5. Review, then merge

1. On GitHub, open a pull request **from your branch into `team`** (in our repo, never into the course repo).
2. One teammate reviews:
   - [ ] the notebook runs top to bottom
   - [ ] results are in `results/`, models in `models/`, no huge files
   - [ ] only the owner's files changed
   - [ ] the numbers make sense (3 seeds, val split)
3. The **reviewer** merges, only after approving. No merge without a review.
4. Everyone then runs `git checkout team && git pull`, and merges `team` into their own branch.

Repo owner, once: *Settings → Branches → Add rule* for `team`: require a pull request and 1 approval.

## 6. Where things go

| What | Where | How |
|---|---|---|
| Data | `data/adc2021/` | read-only, `load("val")` |
| Your notebook | `partN_*.ipynb` | only yours; clear outputs before committing |
| Results | `results/partN*.csv` | `record(...)`: one file per notebook, so no merge conflicts |
| Trained models | `models/<name>-s<seed>/` | `save_model(...)`; anyone can `load_model(...)` |
| A new architecture | `zoo/<name>.py` | `register_builder(...)` (see `zoo/README.md`) |
| A new preprocessing | `zoo/<name>.py` | `register_prep(...)` |
| Synthesis numbers | `results/synthesis.csv` | `record_synthesis(...)` |
| hls4ml projects, submission zips | not in git | regenerate with `to_hls`; send zips to the instructor |

## 7. Rules

- Choose designs on **val**. Score **test** only once, in part 6.
- At least **3 seeds** per design: only ~10 background events set the 1e-5 threshold.
- 🟥 **AI-off**: the model choices, the budget numbers, and the Q&A. You must be able to explain every number.
- Files under 100 MB (GitHub's limit). Never edit `data/`.
