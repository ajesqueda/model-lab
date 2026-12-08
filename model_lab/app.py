"""The web API (FastAPI) and the page it serves.

The server keeps no state: the page sends the data with every request. It is meant
to run on your own machine (`python -m model_lab` binds to 127.0.0.1 only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .data import MAX_ROWS, SAMPLES, DataError, clean, parse_csv, sample, summary
from .evaluate import analyze, score_custom
from .models import ModelError
from .uploads import MAX_UPLOAD_BYTES, UploadError, load

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="model-lab", version=__version__,
              description="Fit generic models to your data, choose with validation, "
                          "and see why a model under- or overfits.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class SampleRequest(BaseModel):
    kind: str = "curve"
    n: int = 120
    noise: float = 0.5
    seed: int = 7


class CsvRequest(BaseModel):
    text: str = Field(max_length=2_000_000)


class XY(BaseModel):
    x: list[float | None] = Field(max_length=MAX_ROWS)
    y: list[float | None] = Field(max_length=MAX_ROWS)


class AnalyzeRequest(XY):
    models: list[dict] = Field(min_length=1, max_length=8)
    seed: int = 0
    focus: int | None = None
    truth: dict | None = None


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/samples")
def list_samples() -> dict:
    return {kind: s.title for kind, s in SAMPLES.items()}


@app.post("/api/sample")
def make_sample(req: SampleRequest) -> dict:
    try:
        return sample(req.kind, req.n, req.noise, req.seed)
    except DataError as exc:
        raise _bad_request(exc) from None


@app.post("/api/parse-csv")
def read_csv(req: CsvRequest) -> dict:
    try:
        return parse_csv(req.text)
    except DataError as exc:
        raise _bad_request(exc) from None


@app.post("/api/summary")
def describe(req: XY) -> dict:
    try:
        return summary(req.x, req.y)
    except DataError as exc:
        raise _bad_request(exc) from None


@app.post("/api/analyze")
def run_analysis(req: AnalyzeRequest) -> dict:
    try:
        x, y, _ = clean(req.x, req.y)
        if req.focus is not None and not 0 <= req.focus < len(req.models):
            raise ModelError("focus must point at one of the chosen models")
        result = analyze(x, y, req.models, req.seed, req.focus, req.truth)
        result["x"], result["y"] = x.tolist(), y.tolist()
        return result
    except (DataError, ModelError) as exc:
        raise _bad_request(exc) from None


@app.post("/api/score-upload")
async def score_upload(file: Annotated[UploadFile, File()],
                       payload: Annotated[str, Form()]) -> dict:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        body = AnalyzeRequest(**json.loads(payload))
        x, y, _ = clean(body.x, body.y)
        predict, description = load(file.filename or "", content)
        result = score_custom(predict, x, y, body.seed, body.models)
        result["description"] = description
        return result
    except (DataError, ModelError, UploadError, ValueError) as exc:
        raise _bad_request(exc) from None
