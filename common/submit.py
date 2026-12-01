"""Package an FPGA design for the instructor's synthesis run (capstone teams with an FPGA target). Any architecture that hls4ml can convert.

    from common.submit import make_submission
    path = make_submission(model, team="qubit_A", name="cnn_rf2", example_input=X[:1], reuse_factor=2)

`model` is a PyTorch model (plain or Brevitas) or a Keras model (Keras 3, QKeras, HGQ). What happens:
  1. The model is saved as a file that contains no code: ONNX/QONNX for PyTorch (the route of Lab 3's notebook 2b), `.keras` for Keras.
  2. hls4ml converts that file and compiles the emulation here, so you know the design converts before you send it.
  3. A zip with the model file and your hls4ml settings is written to `submissions/<team>__<name>.zip`: send that zip to the instructor.
You get back synthesis numbers only (latency, II, DSP, LUT, FF, BRAM, clock estimate). Evaluating your model is your job, in your notebook.
Clock: `clock_period` is 4.5, 5.0 (default) or 5.5 ns. Latency in ns = latency in cycles × your clock period, and the design meets timing only if the
estimated clock in your feedback is at most your clock period.

Rules for the design (see `capstone/targets.md`): the model's output is what the FPGA would output (one score; your threshold is applied after),
and input preprocessing happens before the model, outside it.
"""
import contextlib, io, json, os, re, shutil, tempfile, time, zipfile
import numpy as np

PART = "xcu250-figd2104-2L-e"          # the FPGA part used for every synthesis run (budgets are relative to the baselines on this part)
CLOCK_PERIODS = (4.5, 5.0, 5.5)        # ns: the clock periods a design may be synthesized at (the baselines use 5.0)
SAFE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SAFE_VALUE = re.compile(r"^[A-Za-z0-9_<>,.: \-]{0,64}$")
SETTINGS_KEYS = {"team", "name", "framework", "reuse_factor", "io_type", "clock_period", "default_precision", "strategy", "hls_config",
                 "hls4ml_version", "created"}


def _framework(model):
    mod = type(model).__module__
    if mod.startswith(("keras", "tf_keras", "tensorflow")) or hasattr(model, "get_config") and hasattr(model, "save"):
        return "keras"
    import torch
    if isinstance(model, torch.nn.Module):
        return "pytorch"
    raise TypeError(f"unsupported model type {type(model)}: use a PyTorch (or Brevitas) model or a Keras model")


def _check_name(n, what):
    if not SAFE_NAME.match(str(n)):
        raise ValueError(f"{what} name {n!r} is not allowed: use letters, digits and '_' only, starting with a letter (max 64 characters)")


def check_hls_config(cfg, path="hls_config"):
    """An hls4ml config dict may only contain safe names and plain values (numbers, booleans, short strings such as 'fixed<8,3>')."""
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if not SAFE_NAME.match(str(k)):
                raise ValueError(f"{path}: key {k!r} is not allowed")
            check_hls_config(v, f"{path}.{k}")
    elif isinstance(cfg, (list, tuple)):
        for i, v in enumerate(cfg):
            check_hls_config(v, f"{path}[{i}]")
    elif isinstance(cfg, bool) or isinstance(cfg, (int, float)) or cfg is None:
        return
    elif isinstance(cfg, str):
        if not SAFE_VALUE.match(cfg):
            raise ValueError(f"{path}: value {cfg!r} is not allowed")
    else:
        raise ValueError(f"{path}: values must be numbers, booleans or short strings, not {type(cfg).__name__}")


def check_settings(s):
    """Validate a settings dict (used by make_submission and, on the instructor's side, by tools/synth_batch.py)."""
    extra = set(s) - SETTINGS_KEYS
    if extra:
        raise ValueError(f"unknown settings {sorted(extra)}")
    _check_name(s["team"], "team"); _check_name(s["name"], "design")
    if s["framework"] not in ("onnx", "keras"):
        raise ValueError("framework must be 'onnx' or 'keras'")
    if not (isinstance(s["reuse_factor"], int) and 1 <= s["reuse_factor"] <= 4096):
        raise ValueError("reuse_factor must be an integer between 1 and 4096")
    if s["io_type"] not in ("io_parallel", "io_stream"):
        raise ValueError("io_type must be 'io_parallel' or 'io_stream'")
    if not (isinstance(s["clock_period"], (int, float)) and float(s["clock_period"]) in CLOCK_PERIODS):
        raise ValueError(f"clock_period must be one of {CLOCK_PERIODS} ns")
    if s["strategy"] not in ("Latency", "Resource"):
        raise ValueError("strategy must be 'Latency' or 'Resource'")
    if not re.fullmatch(r"(ap_)?u?fixed<\d{1,3},-?\d{1,3}(,[A-Z_]+){0,3}>", s["default_precision"]):
        raise ValueError("default_precision must look like 'fixed<16,6>'")
    if s.get("hls_config") is not None:
        check_hls_config(s["hls_config"])


def _deep_update(base, extra):
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def check_onnx_names(m):
    """Every node, tensor and graph name must be a safe identifier (hls4ml writes names into the generated C++)."""
    g = m.graph
    for n in g.node:
        _check_name(n.name, "ONNX node")
        for t in list(n.input) + list(n.output):
            if t:
                _check_name(t, "ONNX tensor")
    for t in list(g.input) + list(g.output) + list(g.value_info):
        _check_name(t.name, "ONNX tensor")
    for t in g.initializer:
        _check_name(t.name, "ONNX tensor")


def check_keras_names(model):
    for layer in model.layers:
        _check_name(layer.name, "Keras layer")


def load_keras(path):
    """Load a .keras file in Keras' safe mode (no embedded code); QKeras and HGQ layers are registered if installed."""
    for mod in ("qkeras", "hgq"):
        try:
            __import__(mod)
        except Exception:
            pass
    import keras
    return keras.models.load_model(path, safe_mode=True, compile=False)


def convert(model_path, framework, s, output_dir, compile=False, verbose=False):
    """Convert a submission's model file with hls4ml using its settings. Returns the hls4ml model (used here and by tools/synth_batch.py)."""
    with (contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())):
        return _convert(model_path, framework, s, output_dir, compile)


def _convert(model_path, framework, s, output_dir, compile):
    import hls4ml
    if framework == "onnx":
        import onnx
        from qonnx.core.modelwrapper import ModelWrapper
        mw = ModelWrapper(onnx.load(model_path))
        check_onnx_names(mw.model)
        cfg = hls4ml.utils.config_from_onnx_model(mw, granularity="name", backend="Vitis", default_precision=s["default_precision"],
                                                  default_reuse_factor=s["reuse_factor"])
        cfg["Model"]["Strategy"] = s["strategy"]
        _deep_update(cfg, s.get("hls_config"))
        hm = hls4ml.converters.convert_from_onnx_model(mw, output_dir=output_dir, backend="Vitis", io_type=s["io_type"], hls_config=cfg,
                                                       part=PART, clock_period=s["clock_period"], project_name="myproject")
    else:
        km = load_keras(model_path)
        check_keras_names(km)
        cfg = hls4ml.utils.config_from_keras_model(km, granularity="name", backend="Vitis", default_precision=s["default_precision"],
                                                   default_reuse_factor=s["reuse_factor"])
        cfg["Model"]["Strategy"] = s["strategy"]
        _deep_update(cfg, s.get("hls_config"))
        hm = hls4ml.converters.convert_from_keras_model(km, output_dir=output_dir, backend="Vitis", io_type=s["io_type"], hls_config=cfg,
                                                        part=PART, clock_period=s["clock_period"], project_name="myproject")
    hm.write()
    if compile:
        hm.compile()
    return hm


def _export_onnx(model, example_input, path):
    """PyTorch (plain or Brevitas) -> cleaned QONNX/ONNX with safe, readable names (the steps of Lab 3's notebook 2b, plus channels-last for conv layers)."""
    import torch
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.util.cleanup import cleanup_model
    from qonnx.transformation.gemm_to_matmul import GemmToMatMul
    from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
    from qonnx.transformation.general import GiveUniqueNodeNames, GiveReadableTensorNames
    from common.hls import plain_copy
    model = plain_copy(model)              # ordinary tensors only (see common/hls.py); the team's model is not changed
    x = torch.as_tensor(np.asarray(example_input[:1], dtype=np.float32))
    raw = path + ".raw.onnx"
    try:
        from brevitas.export import export_qonnx
        export_qonnx(model, x, export_path=raw)
    except ImportError:
        torch.onnx.export(model, x, raw, opset_version=14, dynamo=False)
    from common.hls import prepare_onnx
    prepare_onnx(raw)
    m = cleanup_model(ModelWrapper(raw))
    if any(n.op_type.startswith("Conv") for n in m.graph.node):
        m = m.transform(ConvertToChannelsLastAndClean())
    m = cleanup_model(m.transform(GemmToMatMul()))
    m = m.transform(GiveUniqueNodeNames()).transform(GiveReadableTensorNames())
    m.save(path)
    os.remove(raw)


def make_submission(model, team, name, example_input, reuse_factor=1, io_type="io_parallel", clock_period=5.0,
                    default_precision="fixed<16,6>", strategy="Latency", hls_config=None, out_dir="submissions"):
    """Export, convert and compile-check one design, then write submissions/<team>__<name>.zip. Returns the zip path.
    example_input: one (or a few) input samples, already preprocessed, with the batch dimension, e.g. X_test[:1].
    hls_config: optional overrides of hls4ml's config dict (e.g. {"LayerName": {"dense": {"Precision": {"weight": "fixed<6,1>"}}}})."""
    import hls4ml
    fw = _framework(model)
    s = dict(team=team, name=name, framework="keras" if fw == "keras" else "onnx", reuse_factor=int(reuse_factor), io_type=io_type,
             clock_period=float(clock_period), default_precision=default_precision, strategy=strategy, hls_config=hls_config,
             hls4ml_version=hls4ml.__version__, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    check_settings(s)
    work = tempfile.mkdtemp(prefix="submission_")
    try:
        model_file = os.path.join(work, "model.keras" if fw == "keras" else "model.onnx")
        if fw == "keras":
            check_keras_names(model)
            model.save(model_file)
        else:
            _export_onnx(model, example_input, model_file)
        hm = convert(model_file, s["framework"], s, os.path.join(work, "prj"), compile=True)
        y = np.asarray(hm.predict(np.ascontiguousarray(np.asarray(example_input, dtype=np.float32))))
        if not np.all(np.isfinite(y)):
            raise RuntimeError("the hls4ml emulation returns non-finite outputs: check the design before submitting")
        with open(os.path.join(work, "settings.json"), "w") as f:
            json.dump(s, f, indent=1)
        os.makedirs(out_dir, exist_ok=True)
        zpath = os.path.join(out_dir, f"{team}__{name}.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(model_file, os.path.basename(model_file))
            z.write(os.path.join(work, "settings.json"), "settings.json")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"converted and compiled OK -> {zpath}  (send this zip to the instructor)")
    return zpath
