# model-lab

**Bring data, pick models, choose with validation, and see _why_ a model under- or overfits.**

<p align="center">
  <img src="docs/assets/fits.svg?v=51ddecd0" width="100%" alt="The same noisy curve fitted three ways by model-lab: a straight line underfits (bias), a cubic is about right (near the noise floor), and a degree-12 polynomial overfits (variance), each with its real training and validation loss">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#never-choose-with-training-loss"><b>The rules</b></a> &nbsp;·&nbsp;
  <a href="#reading-the-insight"><b>Reading the insight</b></a> &nbsp;·&nbsp;
  <a href="#bring-your-own-model"><b>Your own model</b></a>
</p>

<p align="center">
  Runs on your machine &nbsp;·&nbsp; FastAPI + NumPy &nbsp;·&nbsp; plain JavaScript &nbsp;·&nbsp;
  JSON or ONNX uploads &nbsp;·&nbsp; MIT
</p>

A small open-source web app. Give it a sample dataset or your own CSV, compare generic
models on a proper train / validation / test split, and get a plain-language diagnosis
of the model you pick: bias or variance, how much its coefficients would wobble, and
where its predictions stop being trustworthy. You can also upload a model you trained
elsewhere and score it on the same split. Your data never leaves your machine.

## Quick start

```bash
git clone https://github.com/ajesqueda/model-lab.git
cd model-lab
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m model_lab
```

Your browser opens at http://127.0.0.1:8000. For a one-click tour, open
**http://127.0.0.1:8000/?demo**: it generates a sample and runs every model. Use
`--port 8050` to change the port and `--no-browser` to skip opening a tab. Requires
Python 3.11 or newer; you can also `pip install .` and run `model-lab`.

<details>
<summary><b>See the whole app</b> (a full-page screenshot)</summary>
<p align="center">
  <img src="docs/screenshot.png" width="720" alt="model-lab: a noisy quadratic sample, five models compared on a 60/20/20 split, a degree sweep, and the insight for the chosen model with its bias-variance breakdown and coefficient standard errors">
</p>
</details>

## How it works

```mermaid
flowchart LR
  data["<b>Your data</b><br/>sample or CSV"] --> split{{"shuffle and split<br/>60 / 20 / 20"}}
  split -- training rows --> fit["<b>fit</b> every model<br/>mean · linear · polynomial<br/>ridge · k-NN · yours"]
  split -- validation rows --> choose["<b>choose</b><br/>lowest validation loss"]
  split -- test rows --> report["<b>report</b> test loss<br/>once, winner only"]
  fit --> choose --> report
  choose --> insight["<b>insight</b><br/>bias · variance · noise floor<br/>coefficient SEs · prediction band"]
```

| Step | What you see |
|------|--------------|
| **1. Your data** | Generate a sample (a noisy line, curve or wave with a known true curve) or load a CSV and choose the x and y columns. Rows with a missing value are dropped. |
| **2. Summary** | Row count, mean, median, spread and range per column, the correlation, a scatter plot, and an estimate of the noise level that needs no model. |
| **3. Models** | Mean only (the baseline), linear, polynomial (degree 0–12), ridge (degree and penalty λ) and k-nearest neighbours. |
| **4. Results** | Training, validation and test loss for each model; the lowest validation loss wins and only its test loss is shown, plus the degree sweep below. |
| **5. Insight** | The diagnosis with what to do about it, the fit with its uncertainty band, bias² + variance + noise, and the coefficients with their standard errors. Pick any row to inspect that model. |
| **6. Your model** | Upload a `.json` formula or an `.onnx` model; it's scored on the same split next to the built-in models. |

## Never choose with training loss

<p align="center">
  <img src="docs/assets/sweep.svg?v=61813673" width="100%" alt="Training and validation loss for polynomial degrees 0 to 12: training loss only falls and would pick degree 12, validation loss turns back up and picks degree 4">
</p>

The app enforces three rules:
- **Every model is fit on the training rows only.**
- **Choose with validation.** Training loss always favours the most flexible model: above,
  it would pick degree 12 for data that's really a quadratic.
- **Report test loss once, for the chosen model only.** Choosing by test loss would turn
  the test set into a second validation set and make the reported number optimistic. The
  other models' test losses are never computed, and a test changes every test row to
  prove they can't affect the choice.

## Reading the insight

**The diagnosis** compares training loss, validation loss and the noise floor σ²,
in this order:

```mermaid
flowchart TD
  start(["training loss, validation loss, noise floor σ²"]) --> gap{"validation > 1.5 × training<br/>and the gap > ¼ σ²?"}
  gap -- yes --> var["<b>variance</b> (overfitting)<br/>more data · simpler model · ridge"]
  gap -- no --> floor{"validation ≤ 1.25 × σ²?"}
  floor -- yes --> done["<b>near the noise floor</b><br/>only better inputs can help"]
  floor -- no --> high{"validation > 1.5 × σ²?"}
  high -- yes --> bias["<b>bias</b> (underfitting)<br/>a more flexible model · better features"]
  high -- no --> ok["<b>a reasonable fit</b>"]
```

**The prediction band** shows where the model can be trusted:

<p align="center">
  <img src="docs/assets/band.svg?v=1c059e8e" width="100%" alt="A cubic fit with a band of plus and minus two standard errors: narrow over the training data and widening quickly outside it">
</p>

At a new input x₀ = (1, x, x², …) the fitted curve's standard error is √(x₀ᵀ C x₀),
with C = σ̂²(XᵀX)⁻¹. The *training* x's build C; x₀ is just where you ask for a
prediction. The band is narrowest near the middle of the training x's and widens
quickly outside them, which is why extrapolating is risky.

<details>
<summary><b>Bias and variance:</b> how the 200 retrainings work</summary>

- **Generated sample:** each retraining gets a **fresh** dataset from the true curve, exactly
  the textbook definition. Variance is how much the fits disagree. Bias² is how far their
  average sits from the true curve. Expected error ≈ bias² + variance + σ².
- **Your data:** there's no true curve and no fresh data, so each retraining resamples the
  training rows (the bootstrap). That measures variance; bias can't be measured without
  the truth, so the train/validation pattern is the evidence instead.

</details>

<details>
<summary><b>The noise floor σ²:</b> known for samples, estimated for your data</summary>

For a generated sample it's known exactly. For your data it's estimated without a
model: sort by x, and the difference between neighbouring y's is mostly noise, so
σ² ≈ Σ(yᵢ₊₁ − yᵢ)² / 2(n − 1) (Rice's estimator).

</details>

<details>
<summary><b>Coefficients:</b> reading σ̂²(XᵀX)⁻¹, and the duplicate-column warning</summary>

For linear and polynomial models, Cov(β̂) = σ̂²(XᵀX)⁻¹, with σ̂² = RSS / (n − p) from the
training rows:
- Row and column *i* belong to coefficient *i*: the intercept first, then x, x², and so on.
- The **diagonal** holds each coefficient's variance; its square root is the standard error.
- **Off the diagonal** are covariances between two coefficients, not variances.

High-degree polynomials have columns x, x², x³, … that are almost copies of each other.
When the design matrix's condition number passes 10⁸, the app warns that the
coefficients are unstable even if the curve looks fine.

</details>

## Bring your own model

Upload a JSON formula or an ONNX model; it's scored on the same split as the built-in
models, and its test loss is shown only if it beats all of them on validation.

```json
{"type": "polynomial", "coefficients": [1.0, -2.0, 0.5]}
{"type": "linear", "intercept": 2.0, "slope": 1.5}
```

The first one is y = 1 − 2x + 0.5x², with the constant term listed first. An **ONNX**
model needs one float input of shape `[N, 1]` (or `[N]`) and one number out per row.

<details>
<summary><b>Exporting to ONNX</b> from scikit-learn or PyTorch</summary>

```python
from skl2onnx import to_onnx
onx = to_onnx(model, X_train[:1].astype("float32"))
open("model.onnx", "wb").write(onx.SerializeToString())
```

From PyTorch use `torch.onnx.export`. An uploaded model was trained elsewhere, so its
"training" loss is just its loss on this split's training rows.

</details>

**Why not pickle, joblib or `.py`?** Loading those files runs whatever code is inside
them, so a shared "model" could take over the computer that opens it. They're refused
before being read. JSON is only numbers, and onnxruntime evaluates an ONNX graph without
running Python code. ONNX files that point at external data files on disk are refused
too, so a model can't read files from your machine. Uploads are limited to 5 MB.

## More

<details>
<summary><b>API</b>: the JSON endpoints the page uses</summary>

The server keeps no state; the page sends the data with each request. Interactive docs
are at `/docs` while the app runs.

| Method | Path | Does |
|--------|------|------|
| GET | `/api/samples` | the built-in sample shapes |
| POST | `/api/sample` | generate a sample: `{kind, n, noise, seed}` |
| POST | `/api/parse-csv` | the numeric columns of a CSV: `{text}` |
| POST | `/api/summary` | the data summary: `{x, y}` |
| POST | `/api/analyze` | fit, compare and explain: `{x, y, models, seed, focus, truth}` |
| POST | `/api/score-upload` | score an uploaded model (multipart: `file`, `payload`) |

</details>

<details>
<summary><b>Development</b>: tests, CI and the README graphics</summary>

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
python scripts/make_readme_assets.py    # redraw the README graphics
```

The tests check the statistics against simulation:
- **bias² + variance + σ²** matches the simulated error of fresh predictions within 8%.
- **σ²(XᵀX)⁻¹** matches the spread of 2,000 refits.
- **The prediction band** is narrowest near the mean of the training x's.
- **The test rows** never influence the choice.

They also cover every API endpoint and the upload rules: code-carrying formats are
refused, as are ONNX external data (even pointing at a file that exists) and bad JSON.
The README graphics are drawn from real fits by the app's own code, and a test fails if
one goes stale. CI runs the tests and starts the app.

</details>

**Privacy.** `python -m model_lab` listens on 127.0.0.1 only, so nothing outside your
computer can reach it, and nothing is sent anywhere.

**Background.** Built from BU DX601 (Mathematical Foundations of Machine Learning),
Week 14: sources of error, bias and variance, the variance of OLS, and model selection.
The math behind earlier weeks lives in
[ml-from-scratch](https://github.com/ajesqueda/ml-from-scratch). MIT License.
