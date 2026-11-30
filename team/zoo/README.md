# zoo: shared architectures and preprocessings

One file per architecture, named after it: `zoo/<name>.py`. `load_model` imports every file here, so anyone can reload your models.

```python
# zoo/my_vae.py   (owner: ___)
from teamtools import register_builder, ScoreModel, make_ae

def my_vae(sizes=(57, 32, 8), bits=8):
    ...                                  # build and return an nn.Module that outputs ONE anomaly score
    return model

register_builder("my_vae", my_vae)       # then: save_model(model, "my-vae-s0", "my_vae", dict(sizes=..., bits=...))
```

A new preprocessing works the same way: a class with `name`, `fit`, `__call__` and `to_dict` (copy `Pow2Scale`), then `register_prep(MyPrep)`.
