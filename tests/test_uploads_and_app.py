"""Uploading your own model safely, and the web API end to end."""

import json
import pickle

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from model_lab.app import app
from model_lab.uploads import UploadError, load

client = TestClient(app)


def onnx_line(slope=2.0, intercept=1.0, width=1, external: str | None = None) -> bytes:
    """A tiny ONNX model: y = slope·x + intercept, input [N, width]."""
    w = helper.make_tensor("w", TensorProto.FLOAT, [width, 1], [slope] * width)
    b = helper.make_tensor("b", TensorProto.FLOAT, [1], [intercept])
    if external:
        w.data_location = TensorProto.EXTERNAL
        w.ClearField("float_data")
        entry = w.external_data.add()
        entry.key, entry.value = "location", external
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["xw"]),
         helper.make_node("Add", ["xw", "b"], ["y"])],
        "line", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", width])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 1])], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                              producer_name="test")
    model.ir_version = 8
    return model.SerializeToString()


# --- uploads ------------------------------------------------------------------------------

def test_json_polynomial_and_linear():
    spec = {"type": "polynomial", "coefficients": [1, -2, 0.5]}
    predict, desc = load("m.json", json.dumps(spec).encode())
    assert np.allclose(predict(np.array([0.0, 2.0])), [1.0, -1.0])
    assert "x^2" in desc
    predict, _ = load("m.json", b'{"type": "linear", "intercept": 2, "slope": 1.5}')
    assert np.allclose(predict(np.array([0.0, 2.0])), [2.0, 5.0])


@pytest.mark.parametrize("content, message", [
    (b"not json", "valid JSON"),
    (b"[1, 2]", "object"),
    (b'{"type": "tree"}', "linear"),
    (b'{"type": "polynomial", "coefficients": []}', "1 to 13"),
    (b'{"type": "polynomial", "coefficients": [1, "a"]}', "finite number"),
    (b'{"type": "linear", "intercept": true, "slope": 1}', "finite number"),
])
def test_bad_json_models(content, message):
    with pytest.raises(UploadError, match=message):
        load("m.json", content)


@pytest.mark.parametrize("name", ["model.pkl", "model.joblib", "train.py", "net.pt", "m.PICKLE"])
def test_code_carrying_formats_are_refused_without_being_opened(name):
    evil = pickle.dumps(object())
    with pytest.raises(UploadError, match="run whatever code"):
        load(name, evil)


def test_unknown_extension_and_size_limit():
    with pytest.raises(UploadError, match=r"\.json formula or an \.onnx"):
        load("model.txt", b"{}")
    with pytest.raises(UploadError, match="larger than"):
        load("m.json", b" " * 5_000_001)


def test_onnx_model_runs():
    predict, desc = load("line.onnx", onnx_line(2.0, 1.0))
    assert np.allclose(predict(np.array([0.0, 1.0, 3.0])), [1.0, 3.0, 7.0])
    assert "ONNX" in desc


def test_onnx_external_data_is_refused():
    """A model must not read files from the machine it's scored on."""
    with pytest.raises(UploadError, match="external data"):
        load("weights.onnx", onnx_line(external="weights.bin"))
    for path in ("../../etc/passwd", "pyproject.toml"):  # even a file that exists here
        with pytest.raises(UploadError, match="external data"):
            load("evil.onnx", onnx_line(external=path))


def test_onnx_with_the_wrong_input_width_is_refused():
    with pytest.raises(UploadError, match=r"\[N, 1\]"):
        load("wide.onnx", onnx_line(width=3))


def test_garbage_onnx_is_refused():
    with pytest.raises(UploadError, match="valid ONNX"):
        load("bad.onnx", b"\x00\x01garbage")


# --- the API --------------------------------------------------------------------------------

def test_page_and_static_files_are_served():
    assert "model-lab" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_full_flow_over_http():
    s = client.post("/api/sample", json={"kind": "curve", "n": 100, "noise": 0.5}).json()
    assert client.post("/api/summary", json={"x": s["x"], "y": s["y"]}).json()["n"] == 100
    r = client.post("/api/analyze", json={"x": s["x"], "y": s["y"], "truth": s["truth"],
                                          "models": [{"kind": "linear"},
                                                     {"kind": "polynomial", "degree": 2}]})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][body["winner"]]["test"] is not None
    assert "decomposition" in body["insight"]
    json.dumps(body, allow_nan=False)  # strictly valid JSON for the browser


def test_csv_over_http():
    text = "h,score\n" + "\n".join(f"{i},{3 * i + 1}" for i in range(30))
    out = client.post("/api/parse-csv", json={"text": text}).json()
    assert out["columns"] == ["h", "score"]


@pytest.mark.parametrize("payload", [
    {"x": list(range(5)), "y": list(range(5)), "models": [{"kind": "linear"}]},
    {"x": list(range(30)), "y": list(range(30)), "models": [{"kind": "forest"}]},
    {"x": list(range(30)), "y": list(range(30)), "models": [{"kind": "linear"}], "focus": 4},
])
def test_bad_requests_get_a_400_with_a_reason(payload):
    r = client.post("/api/analyze", json=payload)
    assert r.status_code == 400 and r.json()["detail"]


def test_upload_over_http():
    s = client.post("/api/sample", json={"kind": "line", "n": 100, "noise": 0.3}).json()
    payload = json.dumps({"x": s["x"], "y": s["y"], "models": [{"kind": "mean"}], "seed": 0})
    line = b'{"type": "linear", "intercept": 2, "slope": 1.5}'
    good = client.post("/api/score-upload", data={"payload": payload},
                       files={"file": ("m.json", line)})
    body = good.json()
    assert good.status_code == 200 and body["wins"] and body["test"] is not None
    bad = client.post("/api/score-upload", data={"payload": payload},
                      files={"file": ("m.pkl", pickle.dumps({"a": 1}))})
    assert bad.status_code == 400 and "run whatever code" in bad.json()["detail"]
    onnx_up = client.post("/api/score-upload", data={"payload": payload},
                          files={"file": ("m.onnx", onnx_line(1.5, 2.0))})
    assert onnx_up.status_code == 200
    assert onnx.__version__  # onnx is installed for the external-data check
