# Shared models

One folder per model, written by `save_model(...)`:

```
models/<name>/weights.pt      the state_dict (a few kB to a few MB)
models/<name>/model.json      how to rebuild it (builder + kwargs), owner, metrics, preprocessing, notes
models/<name>/preprocess.npz  optional: constants the score needs (scales, loss weights)
```

- Save: `save_model(model, "ae-6bit-s0", builder="qat_mlp", kwargs=dict(cfg=..., sizes=...), owner="T3", metrics=eff)`.
- Load: `load_model("ae-6bit-s0")`. Custom architectures must be in `team/models_zoo.py` (import it first).
- See all: `list_models()`.
- Name models `<design>-s<seed>`, one folder per seed. Keep each file under 50 MB; delete dead ends you won't present.
