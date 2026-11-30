"""Shared architectures: put every model class/builder the team uses here, so anyone can rebuild a saved model with load_model.

Pattern (one function per architecture, returning an nn.Module; its arguments go into save_model(..., kwargs=...)):

    def my_vae(sizes=(57, 32, 8), bits=8):
        ...
        return model

    register_builder("my_vae", my_vae)

Then, in any notebook:  import models_zoo  (once), and load_model("my-vae-s0") works for everyone.
Built-in builders that need no entry here: "qat_mlp" and "mlp" from common/compress.py.
"""
from teamtools import register_builder  # noqa: F401

# ---- add your builders below (one owner per builder; say who in a comment) ----
