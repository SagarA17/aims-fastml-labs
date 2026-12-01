# AIMS Edge ML for Science: Labs and Assignments

New material appears here as the course goes on. **Everything runs in Google Colab, with a GPU.** You don't need to install anything on your laptop.

## Getting started (first time)
1. Click **Open in Colab** next to the lab in the table below. Sign in with your Google account if asked.
2. **File → Save a copy in Drive.** ⚠️ Do this *first*, or your answers are lost when you close the tab. Your copy opens in a new tab: **work in that one.**
3. **Runtime → Change runtime type → T4 GPU → Save.**
4. Click into the **first code cell** and press **Shift + Enter**. If Colab warns "This notebook was not authored by Google", click **Run anyway**. It downloads the course files (~30 s).
5. Work down the notebook one cell at a time with **Shift + Enter**. The dataset downloads the first time you load it (1–2 min).
6. **Answer questions** by double-clicking the cell that says *Your answers*, typing, then pressing Shift + Enter.
7. Your work saves to Drive automatically (or press **Ctrl/Cmd + S**).

## Coming back later
- Open **your copy** from **Google Drive → Colab Notebooks**, not the link below.
- Colab forgets running results after a break. If you see an error like `name '...' is not defined`, use **Runtime → Run all**. Your written answers stay.
- Optional: set `USE_DRIVE = True` in the first cell to keep the dataset on your Drive, so it doesn't download again each session.

## Handing in an assignment
**File → Download → Download .ipynb**, then submit that file. *(How to submit: announced in class.)*

## Labs
| Lab | Open |
|---|---|
| Lab 1: profiling and rooflines (Day 2) | [Open in Colab](https://colab.research.google.com/github/SagarA17/aims-fastml-labs/blob/main/lab01_profiling/lab01.ipynb) |
| **A1: predict, then measure** (due Fri 27 Nov, 22:00) | [Open in Colab](https://colab.research.google.com/github/SagarA17/aims-fastml-labs/blob/main/A1_budgets/A1.ipynb) |
| Lab 2: compressing a jet tagger (Day 4, both sessions) | [Open in Colab](https://colab.research.google.com/github/SagarA17/aims-fastml-labs/blob/main/lab02_quantization/lab02.ipynb) |
| **A2: let HGQ choose the bit widths (a W tagger at ~50k BOPs)** (due Mon 30 Nov, 22:00) | [Open in Colab](https://colab.research.google.com/github/SagarA17/aims-fastml-labs/blob/main/A2_compression/A2.ipynb) |
| **Capstone** (out Day 5, talks Day 10): start with `capstone/README.md`, then your chit in `capstone/chits.md` and its notebook in `capstone/baselines/`. FPGA teams: also `capstone/fpga_bridge.ipynb` | [Browse the folder](https://github.com/SagarA17/aims-fastml-labs/tree/main/capstone) |
| **Lab 3: hls4ml (Day 6): start here** | [Open in Colab](https://colab.research.google.com/github/SagarA17/aims-fastml-labs/blob/main/lab03_hls4ml/lab03_start.ipynb) |
| **Lab 4: reading a jet particle by particle, in real time (Day 7)** | [Open in Colab](https://colab.research.google.com/github/SagarA17/aims-fastml-labs/blob/main/lab04_deployment/lab04.ipynb) |

| Folder | What |
|---|---|
| `labNN_*/` | In-class lab notebooks. `*_solution.ipynb` files appear after the session. |
| `A*/` | Assignments. Solutions appear after the due date. |

