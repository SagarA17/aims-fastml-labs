"""Lab 4 helpers: ONNX export, ONNX Runtime (ORT) sessions, int8 in ORT, structured pruning, MAC counting, tagging performance.

    from common.deploy import (to_onnx, ort_session, op_counts, torch_logits, ort_logits, ort_int8, prune_structured,
                               count_params, count_macs, rejection, threads)
    path = to_onnx(model, X_test[:1], "onnx/deepsets.onnx")       # PyTorch -> ONNX file (one sample as the example input)
    sess = ort_session(path)                                        # ORT on one CPU thread
    y = sess.run(None, {"x": X_test[:1]})[0]                        # one inference
    path8 = ort_int8(path, X_train[:2000])                          # int8 copy of the ONNX file
    small = prune_structured(model, keep=0.5)                       # remove half of the hidden neurons (a smaller, dense model)
    with threads(1): ...                                            # PyTorch on one CPU thread inside the block
"""
import copy, os, tempfile, warnings
import numpy as np
import torch
import torch.nn as nn


def to_onnx(model, example, path, opset=17):
    """Export a PyTorch model to ONNX. `example`: one input sample with its batch dimension (numpy or torch).
    The batch dimension stays free, so the same file can score the whole test set and also run one jet at a time."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    x = torch.as_tensor(np.asarray(example, dtype=np.float32))
    m = copy.deepcopy(model).cpu().eval()
    kw = dict(input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(m, x, path, dynamo=False, **kw)       # the classic exporter (records one run of the model)
        except Exception:
            torch.onnx.export(m, x, path, dynamo=True, **kw)        # newer PyTorch versions: the torch.export-based exporter
    import onnx
    onnx.checker.check_model(onnx.load(path))
    return path


def ort_session(path, threads=1, optimized_path=None):
    """An ONNX Runtime session on the CPU with `threads` threads and all graph optimisations on.
    optimized_path: also save the graph as ORT rewrote it (to see what ORT changed)."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    if optimized_path:
        so.optimized_model_filepath = optimized_path
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def op_counts(path):
    """How many operations of each type an ONNX file contains, e.g. {'MatMul': 4, 'Relu': 3, ...}."""
    import onnx
    from collections import Counter
    return dict(Counter(n.op_type for n in onnx.load(path).graph.node).most_common())


class threads:
    """`with threads(1): ...` runs PyTorch on n CPU threads inside the block (timing is always done on one thread)."""
    def __init__(s, n):
        s.n = n
    def __enter__(s):
        s.old = torch.get_num_threads(); torch.set_num_threads(s.n)
    def __exit__(s, *a):
        torch.set_num_threads(s.old)


def torch_logits(model, X, bs=2048):
    """Run a PyTorch model over many inputs in batches (small batches keep the graph net's memory low). Returns logits on the CPU."""
    model = model.cpu().eval()               # outside inference mode (a move inside it would make the weights read-only "inference tensors")
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    with torch.inference_mode():
        return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def ort_logits(sess, X, bs=2048):
    """Run an ORT session over many inputs (in batches) and return the outputs as a torch tensor. For scoring, not for timing."""
    X = np.asarray(X, dtype=np.float32)
    out = [sess.run(None, {"x": X[i:i + bs]})[0] for i in range(0, len(X), bs)]
    return torch.from_numpy(np.concatenate(out))


def ort_int8(path, calib_X, out_path=None, n_calib=2000):
    """Write an int8 copy of an ONNX model and return its path.

    Static quantization: weights AND activations in int8, with the activation ranges measured once on `calib_X` (calibration).
    Only the matrix multiplications are quantized. The other operations stay in float: several of our models use a very large
    number (-1e9) to hide padding particles, and an int8 range that has to include -1e9 would round every normal value to zero.
    If static quantization fails for a model, the helper falls back to dynamic quantization (int8 weights; activation ranges
    measured at run time, on every call) and says so."""
    from onnxruntime.quantization import (quantize_static, quantize_dynamic, CalibrationDataReader, QuantFormat, QuantType)
    out_path = out_path or path.replace(".onnx", "_int8.onnx")
    calib = np.asarray(calib_X[:n_calib], dtype=np.float32)

    class Reader(CalibrationDataReader):
        def __init__(s):
            s.it = iter(calib[i:i + 1] for i in range(len(calib)))
        def get_next(s):
            x = next(s.it, None)
            return None if x is None else {"x": x}

    src = path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        tmp = os.path.join(tempfile.mkdtemp(), "pre.onnx")
        quant_pre_process(path, tmp, skip_symbolic_shape=True)
        src = tmp
    except Exception:
        pass
    try:
        quantize_static(src, out_path, Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["MatMul", "Gemm"],
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
        ort_session(out_path)
    except Exception as e:
        print(f"static int8 failed ({type(e).__name__}); using dynamic int8 instead")
        quantize_dynamic(src, out_path, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
    return out_path


def _keep_units(lin, keep):
    n = lin.out_features
    k = max(1, int(round(n * keep)))
    score = lin.weight.detach().norm(dim=1)                         # importance of each output neuron = size of its weights
    return torch.sort(score.topk(k).indices).values


def prune_structured(model, keep=0.5):
    """Structured pruning: return a copy of `model` in which every hidden layer inside an nn.Sequential keeps only the
    fraction `keep` of its neurons (those with the largest weights). The removed neurons are deleted, not set to zero:
    the result is a smaller, ordinary dense model. Layers that feed something outside their nn.Sequential are not touched,
    so the model's inputs, outputs and the connections between its blocks keep their sizes. Fine-tune afterwards."""
    model = copy.deepcopy(model).cpu()
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        layers = list(seq)
        lin_idx = [i for i, l in enumerate(layers) if isinstance(l, nn.Linear)]
        for a, b in zip(lin_idx, lin_idx[1:]):
            if not all(isinstance(l, (nn.ReLU, nn.GELU, nn.Tanh, nn.Identity, nn.Dropout)) for l in layers[a + 1:b]):
                continue                                             # only Linear -> activation -> Linear chains
            la, lb = seq[a], seq[b]
            idx = _keep_units(la, keep)
            na = nn.Linear(la.in_features, len(idx), bias=la.bias is not None)
            nb = nn.Linear(len(idx), lb.out_features, bias=lb.bias is not None)
            with torch.no_grad():
                na.weight.copy_(la.weight[idx])
                if la.bias is not None:
                    na.bias.copy_(la.bias[idx])
                nb.weight.copy_(lb.weight[:, idx])
                if lb.bias is not None:
                    nb.bias.copy_(lb.bias)
            seq[a], seq[b] = na, nb
    return model.eval()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, example):
    """Multiply-accumulates for ONE input, counted by PyTorch's own FLOP counter (every matrix product, including attention)."""
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.as_tensor(np.asarray(example[:1], dtype=np.float32))
    m = copy.deepcopy(model).cpu().eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x)
    return fc.get_total_flops() // 2


def rejection(logits, y, sig=4, eff=0.5):
    """Background rejection of a one-vs-rest tagger for class `sig` (default: top quark) at signal efficiency `eff`:
    keep `eff` of the real top jets, and count how many other jets are kept by mistake. Rejection = 1 / (that fraction); higher is better."""
    p = torch.softmax(torch.as_tensor(logits), 1)[:, sig].numpy()
    y = np.asarray(y)
    s, b = p[y == sig], p[y != sig]
    cut = np.quantile(s, 1 - eff)
    fpr = (b >= cut).mean()
    return float("inf") if fpr == 0 else float(1.0 / fpr)
