# model-lab

**Bring data, pick models, choose with validation, and see _why_ a model under- or overfits.**

A small open-source web app that runs on your own machine. Give it a sample dataset or
your own CSV, compare generic models on a proper train / validation / test split, and
get a plain-language diagnosis of the model you pick: bias or variance, how much its
coefficients would wobble, and where its predictions stop being trustworthy. You can
also upload a model you trained elsewhere and score it on the same split.

Python (FastAPI + NumPy) on the back end, plain JavaScript on the front end, no
outside services: your data never leaves your machine.

<p align="center">
  <img src="docs/screenshot.png" width="720" alt="model-lab: a noisy quadratic sample, five models compared on a 60/20/20 split, a degree sweep where validation picks degree 4 while training would pick 12, and the insight for the chosen model with its bias-variance breakdown and coefficient standard errors">
</p>

## Quick start

```bash
git clone https://github.com/ajesqueda/model-lab.git
cd model-lab
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m model_lab
```

Your browser opens at http://127.0.0.1:8000. For a one-click tour, open
**http://127.0.0.1:8000/?demo**: it generates a sample and runs every model.
Use `--port 8050` to change the port, and `--no-browser` to skip opening a tab.

Requires Python 3.11 or newer. You can also `pip install .` and run `model-lab`.

## What it does

| Step | What you see |
|------|--------------|
| **1. Your data** | Generate a sample (a noisy line, curve or wave with a known true curve) or load a CSV and choose the x and y columns. Rows with a missing value are dropped. |
| **2. Summary** | Row count, mean, median, spread and range per column, the correlation, a scatter plot, and an estimate of the noise level that needs no model. |
| **3. Models** | Mean only (the baseline), linear, polynomial (degree 0–12), ridge (degree and penalty λ) and k-nearest neighbours. |
| **4. Results** | Training, validation and test loss for each model. The lowest **validation** loss wins, and only the winner's **test** loss is shown. A degree sweep shows training loss falling forever while validation loss turns back up. |
| **5. Insight** | A diagnosis (bias, variance, or at the noise floor) with what to do about it; the fit with its uncertainty band; bias² + variance + noise; the coefficients with standard errors and their covariance matrix. Click any row's radio button to inspect that model. |
| **6. Your model** | Upload a `.json` formula or an `.onnx` model; it's scored on the same split next to the built-in models. |

## The rules it enforces

- **Every model is fit on the training rows only.**
- **Choose with validation, never with training loss.** Training loss always favours the
  most flexible model; the sweep shows it picking degree 12 on data that's really a
  quadratic.
- **Report test loss once, for the chosen model only.** Choosing by test loss would turn
  the test set into a second validation set, and the reported number would be
  optimistic. The other models' test losses are never computed, and a test changes every
  test row to prove they can't affect the choice.

## How the insight is worked out

**Diagnosis.** It uses the training loss, the validation loss and the noise floor σ², checked in this order:

| Verdict | Rule | What to do |
|---------|------|------------|
| variance (overfitting) | validation > 1.5 × training, and the gap > ¼ of σ² | more data, a simpler model, or ridge |
| near the noise floor | validation ≤ 1.25 × σ² | only better inputs can help |
| bias (underfitting) | both close together but validation > 1.5 × σ² | a more flexible model or better features |

**The noise floor σ².** For a generated sample it's known exactly. For your data it's
estimated without a model: sort by x, and the difference between neighbouring y's is
mostly noise, so σ² ≈ Σ(yᵢ₊₁ − yᵢ)² / 2(n − 1) (Rice's estimator).

**Bias and variance.** The model is retrained 200 times:
- **Generated sample:** each retraining gets a **fresh** dataset from the true curve, exactly
  the textbook definition. Variance is how much the fits disagree. Bias² is how far
  their average sits from the true curve. Expected error ≈ bias² + variance + σ².
- **Your data:** there's no true curve and no fresh data, so each retraining resamples the
  training rows (the bootstrap). That measures variance; bias can't be measured without
  the truth, so the train/validation pattern is the evidence instead.

**Coefficient uncertainty (linear and polynomial).** Cov(β̂) = σ̂²(XᵀX)⁻¹, with
σ̂² = RSS / (n − p) from the training rows:
- Row and column *i* belong to coefficient *i*: the intercept first, then x, x², and so on.
- The **diagonal** holds each coefficient's variance; its square root is the standard error.
- **Off the diagonal** are covariances between two coefficients, not variances.

**Prediction band.** At a new input x₀ = (1, x, x², …) the fitted curve's standard
error is √(x₀ᵀ C x₀). The *training* x's build C; x₀ is just where you ask for a
prediction. The band is narrowest near the middle of the training x's and widens
quickly outside them, which is why extrapolating is risky.

**Nearly duplicate columns.** High-degree polynomials have columns x, x², x³, … that are
almost copies of each other. When the design matrix's condition number passes 10⁸, the
app warns that the coefficients are unstable even if the curve looks fine.

## Bring your own model

Two formats are accepted:

```json
{"type": "polynomial", "coefficients": [1.0, -2.0, 0.5]}
{"type": "linear", "intercept": 2.0, "slope": 1.5}
```

The first one is y = 1 − 2x + 0.5x², with the constant term listed first.

Or an **ONNX** model with one float input of shape `[N, 1]` (or `[N]`) and one number out
per row. From scikit-learn:

```python
from skl2onnx import to_onnx
onx = to_onnx(model, X_train[:1].astype("float32"))
open("model.onnx", "wb").write(onx.SerializeToString())
```

From PyTorch use `torch.onnx.export`.

**Why not pickle, joblib or `.py`?** Loading those files runs whatever code is inside
them, so a shared "model" could take over the computer that opens it. They're refused
before being read. JSON is only numbers, and onnxruntime evaluates an ONNX graph without
running Python code. ONNX files that point at external data files on disk are refused
too, so a model can't read files from your machine. Uploads are limited to 5 MB.

An uploaded model was trained elsewhere, so its "training" loss is just its loss on this
split's training rows. Its test loss is shown only if it beats every built-in model on
validation.

## API

The page talks to a small JSON API. The server keeps no state, and the page sends the
data with each request. Interactive docs are at `/docs` while the app runs.

| Method | Path | Does |
|--------|------|------|
| GET | `/api/samples` | the built-in sample shapes |
| POST | `/api/sample` | generate a sample: `{kind, n, noise, seed}` |
| POST | `/api/parse-csv` | the numeric columns of a CSV: `{text}` |
| POST | `/api/summary` | the data summary: `{x, y}` |
| POST | `/api/analyze` | fit, compare and explain: `{x, y, models, seed, focus, truth}` |
| POST | `/api/score-upload` | score an uploaded model (multipart: `file`, `payload`) |

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests check the statistics against simulation:
- **bias² + variance + σ²** matches the simulated error of fresh predictions within 8%.
- **σ²(XᵀX)⁻¹** matches the spread of 2,000 refits.
- **The prediction band** is narrowest near the mean of the training x's.
- **The test rows** never influence the choice.

They also cover every API endpoint and the upload rules: code-carrying formats are
refused, as are ONNX external data (even pointing at a file that exists) and bad JSON.
CI runs the tests and starts the app.

## Privacy

`python -m model_lab` listens on 127.0.0.1 only, so nothing outside your computer can
reach it, and nothing is sent anywhere.

## Background

Built from BU DX601 (Mathematical Foundations of Machine Learning), Week 14: sources of
error, bias and variance, the variance of OLS, and model selection. The math behind
earlier weeks lives in [ml-from-scratch](https://github.com/ajesqueda/ml-from-scratch).

MIT License.
