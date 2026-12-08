"""Draw the README's animated graphics from real fits made by the app's own code.

    python scripts/make_readme_assets.py

- docs/assets/fits.svg   one sample, three polynomial fits: too simple, about right,
                         too flexible, with their real losses and the app's verdict
- docs/assets/sweep.svg  training vs validation loss by degree: what each one picks
- docs/assets/band.svg   a fit's ±2 standard-error band widening outside the data

Same sample and split as the app's demo (/?demo). The motion is CSS inside each SVG,
so it plays in a GitHub README, where scripts can't run; reduced-motion viewers see
the finished picture. The README links carry each file's fingerprint (?v=…), so a
redrawn picture gets a new address and no cache shows the old one.
tests/test_readme_assets.py fails if anything here goes stale.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_lab.data import SAMPLES, sample  # noqa: E402
from model_lab.evaluate import (  # noqa: E402
    coefficient_table,
    degree_sweep,
    diagnose,
    mse,
    prediction_band,
    split,
)
from model_lab.models import fit  # noqa: E402

OUT = ROOT / "docs" / "assets"
README = ROOT / "README.md"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"
INK, INK2, LINE, BG = "#1d1d1f", "#6e6e73", "#e3e3e8", "#fbfbfd"
TRAIN, VAL, TRUTH, BLUE = "#0071e3", "#e8710a", "#1d9e4b", "#0071e3"
VERDICT = {"bias": ("#fff4e5", "#b26a00"), "variance": ("#fdecea", "#d93025"),
           "near": ("#e8f5ec", "#1d9e4b"), "a reasonable": ("#e8f5ec", "#1d9e4b")}
REDUCE = ("@media (prefers-reduced-motion: reduce) { * { animation: none !important; "
          "opacity: 1 !important; transform: none !important; } "
          ".draw { stroke-dashoffset: 0 !important; } }")
STYLE = "\n".join([
    f"  .t {{ font: 600 15px {SANS}; fill: {INK}; }}",
    f"  .s {{ font: 400 12px {SANS}; fill: {INK2}; }}",
    f"  .m {{ font: 500 12px {MONO}; fill: {INK2}; }}",
    f"  .ax {{ font: 400 11px {SANS}; fill: {INK2}; }}",
    "  .draw { stroke-dasharray: 1; stroke-dashoffset: 1;",
    "          animation: draw 1.4s ease-out forwards; }",
    "  .fade { opacity: 0; animation: show .6s ease-out forwards; }",
    "  .pop { opacity: 0; transform-box: fill-box; transform-origin: center;",
    "         animation: pop .45s cubic-bezier(.3,1.5,.5,1) forwards; }",
    "  @keyframes draw { to { stroke-dashoffset: 0; } }",
    "  @keyframes show { to { opacity: 1; } }",
    "  @keyframes pop { from { opacity: 0; transform: scale(.6); }",
    "                   to { opacity: 1; transform: none; } }",
])


def demo():
    """The app's demo data: the noisy curve sample, split with seed 0."""
    s = sample("curve", 120, 0.5, 7)
    x, y = np.array(s["x"]), np.array(s["y"])
    return x, y, split(len(x), 0)


def _svg(w, h, label, body):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{escape(label)}">',
        f"<style>{STYLE}\n{REDUCE}</style>",
        f'<rect width="{w}" height="{h}" rx="16" fill="{BG}"/>',
        *body, "</svg>"]) + "\n"


class Panel:
    """A plot area: data → pixels, plus a clip so curves leave through the edge."""

    def __init__(self, key, x0, y0, w, h, xr, yr):
        self.key, self.x0, self.y0, self.w, self.h, self.xr, self.yr = key, x0, y0, w, h, xr, yr

    def sx(self, v):
        return self.x0 + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * self.w

    def sy(self, v):
        return self.y0 + self.h - (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * self.h

    def clip(self):
        return (f'<clipPath id="c{self.key}"><rect x="{self.x0}" y="{self.y0}" width="{self.w}" '
                f'height="{self.h}"/></clipPath>')

    def path(self, xs, ys, attrs, delay):
        d = "".join(f"{'L' if i else 'M'}{self.sx(a):.1f},{self.sy(b):.1f}"
                    for i, (a, b) in enumerate(zip(xs, ys, strict=True)))
        return (f'<path class="draw" pathLength="1" d="{d}" fill="none" {attrs} '
                f'clip-path="url(#c{self.key})" style="animation-delay:{delay:.2f}s"/>')


def fits() -> str:
    x, y, (tr, va, _) = demo()
    w, h = 1200, 510
    pw, ph, top = 340, 250, 130
    grid = np.linspace(x.min(), x.max(), 160)
    yr = (y.min() - 1.5, y.max() + 1.5)
    body = ['<text class="t" x="40" y="48" style="font-size:22px">'
            'The same data, three models</text>',
            '<text class="s" x="40" y="74" style="font-size:14px">Fit on the training rows '
            '(blue), judged on the validation rows (orange). Too simple misses the shape; too '
            'flexible chases the noise.</text>']
    labels = {1: "Degree 1: too simple", 3: "Degree 3: about right",
              12: "Degree 12: too flexible"}
    for k, degree in enumerate((1, 3, 12)):
        x0 = 40 + k * (pw + 40)
        p = Panel(k, x0, top, pw, ph, (x.min() - 0.2, x.max() + 0.2), yr)
        m = fit({"kind": "polynomial", "degree": degree}, x[tr], y[tr])
        t, v = mse(y[tr], m.predict(x[tr])), mse(y[va], m.predict(x[va]))
        verdict = diagnose(t, v, 0.25)["verdict"]
        bg, fg = VERDICT[next(key for key in VERDICT if verdict.startswith(key))]
        delay = 0.3 + 1.1 * k
        body.append(f'<g class="fade" style="animation-delay:{0.15 * k:.2f}s">')
        body.append(p.clip())
        body.append(f'<rect x="{x0}" y="{top}" width="{pw}" height="{ph}" rx="10" fill="#fff" '
                    f'stroke="{LINE}"/>')
        body.append(f'<text class="t" x="{x0}" y="{top - 14}">{labels[degree]}</text>')
        for idx, color in ((tr, TRAIN), (va, VAL)):
            body += [f'<circle cx="{p.sx(a):.1f}" cy="{p.sy(b):.1f}" r="2.6" fill="{color}" '
                     f'opacity=".55"/>' for a, b in zip(x[idx], y[idx], strict=True)]
        body.append("</g>")
        body.append(p.path(grid, m.predict(grid), f'stroke="{INK}" stroke-width="2.6"', delay))
        ty = top + ph + 30
        body.append(f'<g class="fade" style="animation-delay:{delay + 0.9:.2f}s">'
                    f'<text class="m" x="{x0}" y="{ty}">training {t:.2f}  ·  validation {v:.2f}'
                    f'</text></g>')
        chip = verdict.split(" (")[0]
        chip_w = 14 + 7.4 * len(chip)
        body.append(f'<g class="pop" style="animation-delay:{delay + 1.2:.2f}s">'
                    f'<rect x="{x0}" y="{ty + 14}" width="{chip_w:.0f}" height="26" rx="13" '
                    f'fill="{bg}"/><text x="{x0 + 10}" y="{ty + 32}" style="font: 600 13px {SANS}; '
                    f'fill: {fg}">{escape(chip)}</text></g>')
    body.append(f'<text class="s" x="40" y="{h - 18}">Real fits from model-lab on its demo '
                f'sample (a noisy quadratic, σ² = 0.25). Verdicts are the app\'s own diagnosis.'
                f'</text>')
    return _svg(w, h, "The same data fitted three ways: degree 1 underfits (bias), degree 3 is "
                "about right (near the noise floor), degree 12 overfits (variance)", body)


def sweep() -> str:
    x, y, (tr, va, _) = demo()
    s = degree_sweep(x, y, tr, va)
    w, h = 1200, 420
    deg = np.array(s["degrees"])
    lt, lv = np.log10(s["train"]), np.log10(s["val"])
    lo, hi = min(lt.min(), lv.min()) - 0.15, max(lt.max(), lv.max()) + 0.15
    p = Panel("s", 110, 90, 1000, 250, (0, deg.max()), (lo, hi))
    body = [p.clip(),
            '<text class="t" x="40" y="48" style="font-size:22px">Never choose with training '
            'loss</text>',
            '<text class="s" x="40" y="72" style="font-size:14px">Polynomials of degree 0–12 '
            'on the same split. Training loss only ever falls; validation loss turns back up.'
            '</text>',
            f'<line x1="{p.x0}" y1="{p.y0 + p.h}" x2="{p.x0 + p.w}" y2="{p.y0 + p.h}" '
            f'stroke="#c7c7cc"/>']
    for d in deg:
        body.append(f'<text class="ax" x="{p.sx(d):.1f}" y="{p.y0 + p.h + 18}" '
                    f'text-anchor="middle">{d}</text>')
    for v in (0.2, 0.5, 1, 2, 5, 10, 20):
        if lo <= np.log10(v) <= hi:
            body.append(f'<line x1="{p.x0}" x2="{p.x0 + p.w}" y1="{p.sy(np.log10(v)):.1f}" '
                        f'y2="{p.sy(np.log10(v)):.1f}" stroke="#f0f0f3"/>'
                        f'<text class="ax" x="{p.x0 - 8}" y="{p.sy(np.log10(v)) + 4:.1f}" '
                        f'text-anchor="end">{v:g}</text>')
    body.append(f'<text class="ax" x="{p.x0 + p.w / 2}" y="{h - 30}" text-anchor="middle">'
                f'polynomial degree (more flexible →)</text>'
                f'<text class="ax" x="40" y="{p.y0 + p.h / 2}" transform="rotate(-90 40 '
                f'{p.y0 + p.h / 2})" text-anchor="middle">MSE (log scale)</text>')
    body.append(p.path(deg, lt, f'stroke="{TRAIN}" stroke-width="3"', 0.3))
    body.append(p.path(deg, lv, f'stroke="{VAL}" stroke-width="3"', 0.6))
    for i, d in enumerate(deg):
        body.append(f'<g class="pop" style="animation-delay:{0.3 + 0.1 * i:.2f}s">'
                    f'<circle cx="{p.sx(d):.1f}" cy="{p.sy(lt[i]):.1f}" r="4" fill="{TRAIN}"/>'
                    f'<circle cx="{p.sx(d):.1f}" cy="{p.sy(lv[i]):.1f}" r="4" fill="{VAL}"/></g>')
    for d, color, text, dy in ((s["chosen_by_training"], TRAIN, "training picks", 0),
                               (s["chosen_by_validation"], VAL, "validation picks", 0)):
        xx = p.sx(d)
        anchor = "end" if d == deg.max() else "start"
        off = -8 if anchor == "end" else 8
        body.append(f'<g class="pop" style="animation-delay:2.3s">'
                    f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{p.y0}" y2="{p.y0 + p.h}" '
                    f'stroke="{color}" stroke-dasharray="5 5" stroke-width="1.6"/>'
                    f'<text x="{xx + off:.1f}" y="{p.y0 + 16 + dy}" text-anchor="{anchor}" '
                    f'style="font: 700 14px {SANS}; fill: {color}">{text} {d}</text></g>')
    body.append(f'<text class="s" x="{p.x0 + p.w}" y="{h - 12}" text-anchor="end">'
                f'Same demo sample and split as the app. The truth is a quadratic, so validation '
                f'is right to stay low.</text>')
    return _svg(w, h, f"Training loss falls with every degree and would pick degree "
                f"{s['chosen_by_training']}; validation loss turns back up and picks degree "
                f"{s['chosen_by_validation']}", body)


def band() -> str:
    x, y, (tr, _, _) = demo()
    m = fit({"kind": "polynomial", "degree": 3}, x[tr], y[tr])
    table = coefficient_table(m, x[tr], y[tr])
    span = np.ptp(x)
    grid = np.linspace(x.min() - 0.5 * span, x.max() + 0.5 * span, 240)
    se = np.array(prediction_band(m, table, grid))
    curve = m.predict(grid)
    truth = SAMPLES["curve"].truth(grid)
    w, h = 1200, 420
    p = Panel("b", 60, 90, 1080, 270, (grid[0], grid[-1]), (y.min() - 4, y.max() + 6))
    lo_x, hi_x = float(x[tr].min()), float(x[tr].max())
    up = " ".join(f"{p.sx(a):.1f},{p.sy(b):.1f}" for a, b in zip(grid, curve + 2 * se, strict=True))
    dn = " ".join(f"{p.sx(a):.1f},{p.sy(b):.1f}"
                  for a, b in reversed(list(zip(grid, curve - 2 * se, strict=True))))
    body = [p.clip(),
            '<text class="t" x="40" y="48" style="font-size:22px">How far can you trust the '
            'curve?</text>',
            '<text class="s" x="40" y="72" style="font-size:14px">The band is ±2 standard '
            'errors, √(x₀ᵀ C x₀) with C = σ̂²(XᵀX)⁻¹. Narrowest near the middle of the training '
            'data, it opens up fast outside it.</text>',
            f'<rect x="{p.sx(lo_x):.1f}" y="{p.y0}" width="{p.sx(hi_x) - p.sx(lo_x):.1f}" '
            f'height="{p.h}" fill="#f2f2f5"/>',
            f'<text class="ax" x="{p.sx(lo_x) + 8:.1f}" y="{p.y0 + 16}">training range</text>',
            f'<text class="ax" x="{p.sx(grid[0]) + 8:.1f}" y="{p.y0 + 16}" '
            f'style="fill:#d93025">extrapolating</text>',
            f'<text class="ax" x="{p.sx(grid[-1]) - 8:.1f}" y="{p.y0 + 16}" text-anchor="end" '
            f'style="fill:#d93025">extrapolating</text>',
            f'<polygon class="fade" points="{up} {dn}" fill="{BLUE}" opacity="0" '
            f'clip-path="url(#cb)" style="animation-delay:1.5s; fill-opacity:.16"/>']
    body += [f'<circle cx="{p.sx(a):.1f}" cy="{p.sy(b):.1f}" r="2.6" fill="{TRAIN}" '
             f'opacity=".5"/>' for a, b in zip(x[tr], y[tr], strict=True)]
    body.append(p.path(grid, truth, f'stroke="{TRUTH}" stroke-width="2" stroke-dasharray="6 5"',
                       0.2).replace('class="draw" ', 'class="fade" ').replace(
                           'pathLength="1" ', ''))
    body.append(p.path(grid, curve, f'stroke="{INK}" stroke-width="2.6"', 0.4))
    body.append(f'<text class="s" x="40" y="{h - 18}">Degree-3 fit on the demo sample: '
                f'black is the fit, dashed green the true curve, blue the ±2 SE band.</text>')
    return _svg(w, h, "A cubic fit with its two-standard-error band: narrow over the training "
                "data, widening quickly outside it", body)


def build() -> dict[str, str]:
    return {"fits.svg": fits(), "sweep.svg": sweep(), "band.svg": band()}


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def stamp(readme: str, files: dict[str, str]) -> str:
    for name, text in files.items():
        readme = re.sub(rf"docs/assets/{re.escape(name)}(\?v=[0-9a-f]+)?",
                        f"docs/assets/{name}?v={fingerprint(text)}", readme)
    return readme


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = build()
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"wrote docs/assets/{name}")
    README.write_text(stamp(README.read_text(encoding="utf-8"), files), encoding="utf-8")
    print("stamped README image links")


if __name__ == "__main__":
    main()
