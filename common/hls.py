"""Bridge: Brevitas QAT model (built with common.compress.qat_mlp) -> QONNX -> hls4ml -> compiled C++ emulation.

Two details are handled here for you, so the hls4ml emulation matches Brevitas BIT-EXACTLY:
  * Biases are quantized in Brevitas (qat_mlp does this). With float biases, hls4ml has to choose a fixed-point type for them, and outputs drift.
  * `hls_predict` feeds hls4ml inputs that are already on the input quantizer's grid. A raw float input would first be cast to
    hls4ml's default type and then rounded again by the Quant layer (double rounding), changing a small fraction of results.
No Vivado/Vitis is needed for conversion or emulation. Synthesis (resources, latency) is a separate step.

The export always works on a clean copy of the model (`plain_copy`): a model that was moved between devices inside `torch.inference_mode()`
(e.g. evaluated on a GPU) holds "inference tensors", which the ONNX exporter of recent PyTorch versions refuses. Your model itself is not changed.
`prepare_onnx` then repairs two details of the exported file that the QONNX clean-up trips over (a tensor used twice by one operation, as in x * x,
and a Linear layer without a bias). Both leave the computation unchanged.
"""
import copy, os, io, contextlib, warnings
import numpy as np
import torch


def plain_copy(model):
    """A copy of `model` (CPU, eval mode) in which every tensor is an ordinary tensor. Tensors created inside torch.inference_mode()
    (for example by moving the model to the GPU and back during an evaluation) are cloned; the values are unchanged."""
    def fix(t):
        return t.clone() if isinstance(t, torch.Tensor) and t.is_inference() else t
    with torch.no_grad():
        m = copy.deepcopy(model).cpu()
        for mod in m.modules():
            for name, p in list(mod._parameters.items()):
                if p is not None and p.is_inference():
                    mod._parameters[name] = torch.nn.Parameter(p.clone(), requires_grad=p.requires_grad)
            for name, b in list(mod._buffers.items()):
                mod._buffers[name] = fix(b)
            for name, v in list(vars(mod).items()):
                if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter):
                    setattr(mod, name, fix(v))
    return m.eval()


def prepare_onnx(onnx_path):
    """In place, before the QONNX clean-up, two repairs of the exported file (same computation, both exporters):
      * when one operation uses the same tensor twice (e.g. x * x for a square), it gets a copy of the operation that produced that tensor:
        the clean-up renames only the first of two identical inputs, which leaves the second pointing at a tensor that no longer exists;
      * a Gemm (a Linear layer) without a bias gets a zero bias, which a later QONNX step expects."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path)
    g = m.graph
    changed = False
    shapes = {t.name: [d.dim_value for d in t.type.tensor_type.shape.dim] for t in list(g.value_info) + list(g.output)}
    inits = {t.name: t for t in g.initializer}
    for node in g.node:
        if node.op_type == "Gemm" and len(node.input) == 2:
            out = shapes.get(node.output[0])
            n_out = out[-1] if out and out[-1] else None
            if n_out is None and node.input[1] in inits:
                trans_b = any(a.name == "transB" and a.i == 1 for a in node.attribute)
                n_out = inits[node.input[1]].dims[0 if trans_b else 1]
            if n_out:
                name = (node.name or "gemm") + "_zero_bias"
                g.initializer.append(numpy_helper.from_array(np.zeros(n_out, np.float32), name))
                node.input.append(name)
                changed = True
    producer = {o: i for i, n in enumerate(g.node) for o in n.output}
    for node in list(g.node):
        seen = set()
        for k, t in enumerate(node.input):
            if t and t in seen and t in producer:
                src = g.node[producer[t]]
                dup = onnx.helper.make_node(src.op_type, list(src.input), [t + f"_copy{k}"], name=(src.name or "node") + f"_copy{k}",
                                            domain=src.domain)
                dup.attribute.extend(src.attribute)
                g.node.insert(producer[t] + 1, dup)
                producer = {o: i for i, n in enumerate(g.node) for o in n.output}
                node.input[k] = t + f"_copy{k}"
                changed = True
            seen.add(t)
    if changed:
        onnx.save(m, onnx_path)
    return changed


def to_hls(model, output_dir="hls_prj", in_features=16, reuse_factor=1, io_type="io_parallel",
           part="xcu250-figd2104-2L-e", backend="Vitis", default_precision="fixed<16,6>", compile=True, verbose=False,
           clock_period=5.0, project_name="myproject"):
    """Convert a Brevitas model to an hls4ml model. Returns (hls_model, hls_config)."""
    warnings.filterwarnings("ignore")
    from brevitas.export import export_qonnx
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.util.cleanup import cleanup_model
    from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
    from qonnx.transformation.gemm_to_matmul import GemmToMatMul
    import hls4ml

    model = model.eval()
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, "model_qonnx.onnx")
    export_qonnx(plain_copy(model), torch.zeros(1, in_features), export_path=onnx_path)
    prepare_onnx(onnx_path)
    m = cleanup_model(ModelWrapper(onnx_path))
    m = cleanup_model(m.transform(ConvertToChannelsLastAndClean()).transform(GemmToMatMul()))
    with (contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())):
        cfg = hls4ml.utils.config.config_from_onnx_model(m, granularity="name", backend=backend,
                                                         default_precision=default_precision, default_reuse_factor=reuse_factor)
        hm = hls4ml.converters.convert_from_onnx_model(m, output_dir=output_dir, io_type=io_type, backend=backend,
                                                       hls_config=cfg, part=part, clock_period=clock_period,
                                                       project_name=project_name)
        if compile:
            hm.compile()
    return hm, cfg


def quantize_inputs(model, X):
    """Run only the model's input quantizer (the first module), giving values on the exact grid the FPGA sees."""
    with torch.no_grad():
        out = model[0](torch.as_tensor(X))
        out = out.value if hasattr(out, "value") else out
    return out.numpy().astype(np.float32)


def hls_predict(hls_model, model, X):
    """hls4ml C++ emulation on inputs pre-quantized by the Brevitas input quantizer."""
    xq = np.ascontiguousarray(quantize_inputs(model, X))
    return np.asarray(hls_model.predict(xq)).reshape(len(xq), -1)


def check_bit_exact(hls_model, model, X):
    """Returns (max_abs_diff, prediction_agreement) between Brevitas and the hls4ml emulation."""
    with torch.no_grad():
        yb = model(torch.as_tensor(X)).numpy()
    yh = hls_predict(hls_model, model, X)
    return float(np.abs(yb - yh).max()), float((yb.argmax(1) == yh.argmax(1)).mean())


def layer_types(hls_model):
    """{layer name: {variable: ap type}} as chosen by hls4ml: weights, biases, results, accumulators."""
    out = {}
    for layer in hls_model.get_layers():
        d = {}
        for k, v in layer.attributes.items():
            if hasattr(v, "precision") and hasattr(v, "type"):
                d[k] = str(v.precision)
            elif k.endswith("_t") and hasattr(v, "precision"):
                d[k] = str(v.precision)
        try:
            d["result"] = str(layer.get_output_variable().type.precision)
        except Exception:
            pass
        acc = layer.get_attr("accum_t")
        if acc is not None:
            d["accum"] = str(acc.precision)
        out[layer.name] = d
    return out


def dense_summary(hls_model):
    """Per Dense layer (and per element-wise multiplication): MACs, zero weights (pruned or quantized to 0), the multipliers left to build, and the reuse factor.
    `mults_needed` = non-zero weights / RF is a first-order estimate of multiplier count. Synthesis decides DSP vs. LUT."""
    rows = []
    for L in hls_model.get_layers():
        if L.class_name == "Merge" and str(L.get_attr("op")).lower() == "multiply":     # element-wise products (e.g. the square in an anomaly score)
            n = int(np.prod(L.get_output_variable().shape))
            rows.append(dict(layer=L.name, macs=n, zero_weights=0, nonzero=n, reuse_factor=1, mults_needed=n,
                             weight_t="(no weights)", accum_t=str(L.get_output_variable().type.precision)))
            continue
        if L.class_name != "Dense":
            continue
        n_in, n_out, rf = L.get_attr("n_in"), L.get_attr("n_out"), L.get_attr("reuse_factor")
        nz = getattr(L.weights.get("weight"), "nzeros", 0)
        rows.append(dict(layer=L.name, macs=int(n_in * n_out), zero_weights=int(nz), nonzero=int(n_in * n_out - nz), reuse_factor=int(rf),
                         mults_needed=int(-(-(n_in * n_out - nz) // rf)),
                         weight_t=str(L.get_attr("weight_t").precision), accum_t=str(L.get_attr("accum_t").precision)))
    return rows

