# models

One folder per trained model, written by `save_model`: `<name>-s<seed>/weights.pt` + `model.json` (how to rebuild it, its preprocessing, its scores).

- Load: `model = load_model("baseline-ae-8bit-s0")`; its preprocessing is `model.prep`.
- List: `list_models()`.
- Keep each file under 50 MB; delete dead ends you won't present.
