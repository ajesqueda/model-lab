"""Bring your own model, safely: a JSON formula or an ONNX file.

Pickle, joblib and .py files are refused on purpose. Loading them runs whatever code
is inside, so a shared "model" could take over the machine. JSON is just numbers, and
ONNX describes a computation graph that onnxruntime evaluates without running Python
code. ONNX files can also point at "external data" files on disk; those are refused
too, so a model can't read files from the machine it's scored on.

JSON formats:
    {"type": "polynomial", "coefficients": [c0, c1, c2]}   c0 + c1·x + c2·x²
    {"type": "linear", "intercept": 2.0, "slope": 1.5}

ONNX: one float input of shape [N, 1] (or [N]) and an output with one number per row.
Export from scikit-learn with skl2onnx, or from PyTorch with torch.onnx.export.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np

MAX_UPLOAD_BYTES = 5_000_000
MAX_COEFFICIENTS = 13
REFUSED = {
    ".pkl": "a pickle", ".pickle": "a pickle", ".joblib": "a joblib file",
    ".py": "Python code", ".pt": "a PyTorch pickle", ".pth": "a PyTorch pickle",
    ".h5": "a Keras file", ".keras": "a Keras file",
}

Predict = Callable[[np.ndarray], np.ndarray]


class UploadError(ValueError):
    pass


def load(filename: str, content: bytes) -> tuple[Predict, str]:
    """A predict function for the uploaded file, and a one-line description of it."""
    if len(content) > MAX_UPLOAD_BYTES:
        raise UploadError(f"the file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB")
    name = filename.lower()
    suffix = name[name.rfind("."):] if "." in name else ""
    if suffix in REFUSED:
        raise UploadError(
            f"{filename} is {REFUSED[suffix]}. Loading it would run whatever code is "
            "inside it, so it isn't accepted. Export the model to ONNX instead, or "
            "describe it as JSON (see the format in the README).")
    if suffix == ".json":
        return load_json(content)
    if suffix == ".onnx":
        return load_onnx(content)
    raise UploadError("upload a .json formula or an .onnx model")


def load_json(content: bytes) -> tuple[Predict, str]:
    try:
        spec = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadError(f"that isn't valid JSON: {exc}") from None
    if not isinstance(spec, dict):
        raise UploadError("the JSON must be an object with a \"type\"")
    kind = spec.get("type")
    if kind == "linear":
        coef = [spec.get("intercept"), spec.get("slope")]
    elif kind == "polynomial":
        coef = spec.get("coefficients")
        if not isinstance(coef, list) or not 1 <= len(coef) <= MAX_COEFFICIENTS:
            raise UploadError(f"\"coefficients\" must be a list of 1 to {MAX_COEFFICIENTS} "
                              "numbers, constant term first")
    else:
        raise UploadError("\"type\" must be \"linear\" or \"polynomial\"")
    if not all(isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c)
               for c in coef):
        raise UploadError("every coefficient must be a finite number")
    c = np.array(coef, dtype=float)
    terms = " + ".join(f"{v:g}" + ("" if i == 0 else "·x" if i == 1 else f"·x^{i}")
                       for i, v in enumerate(c))
    return (lambda x: np.vander(np.asarray(x, float), len(c), increasing=True) @ c), (
        f"Your formula: y = {terms}")


def _tensors(graph):
    """Every tensor stored in an ONNX graph, including inside nested subgraphs."""
    yield from graph.initializer
    for sparse in graph.sparse_initializer:
        yield sparse.values
        yield sparse.indices
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("t"):
                yield attr.t
            yield from attr.tensors
            if attr.HasField("g"):
                yield from _tensors(attr.g)
            for sub in attr.graphs:
                yield from _tensors(sub)


def load_onnx(content: bytes) -> tuple[Predict, str]:
    import onnx
    import onnxruntime as ort

    try:
        model = onnx.load_from_string(content)
    except Exception as exc:  # onnx raises several unrelated types for bad files
        raise UploadError(f"that isn't a valid ONNX model: {exc}") from None
    # Before anything else touches the file system: a model must not point at files on
    # this machine (the checker below would already look them up on disk).
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in _tensors(model.graph)):
        raise UploadError("the model refers to external data files, which aren't allowed: "
                          "save it with all weights inside the .onnx file")
    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        raise UploadError(f"that isn't a valid ONNX model: {exc}") from None
    try:
        session = ort.InferenceSession(content, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise UploadError(f"onnxruntime can't load the model: {exc}") from None
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise UploadError(f"the model must take exactly one input; it takes {len(inputs)}")
    shape = inputs[0].shape
    # a named or missing dimension (like "N") is fine; a fixed one must be 1
    fixed_width = len(shape) == 2 and isinstance(shape[1], int) and shape[1] != 1
    if len(shape) not in (1, 2) or fixed_width:
        raise UploadError(f"the input must have shape [N, 1] or [N]; it has {shape}")
    name, rank = inputs[0].name, len(shape)

    def predict(x):
        x = np.asarray(x, np.float32)
        feed = x.reshape(-1, 1) if rank == 2 else x
        out = np.asarray(session.run(None, {name: feed})[0], float).reshape(-1)
        if out.shape != (len(x),):
            raise UploadError(f"the model returned {out.size} values for {len(x)} rows")
        return out

    return predict, f"Your ONNX model ({model.producer_name or 'unknown exporter'})"
