"""The README's graphics: valid, drawn from the app's current code, and cache-proof."""

import importlib.util
import re
from pathlib import Path
from xml.dom import minidom

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("assets", ROOT / "scripts" / "make_readme_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)
BUILT = assets.build()


@pytest.mark.parametrize("name", sorted(BUILT))
def test_committed_graphics_are_valid_and_up_to_date(name):
    """Regenerate with: python scripts/make_readme_assets.py"""
    committed = (ROOT / "docs" / "assets" / name).read_text(encoding="utf-8")
    minidom.parseString(committed)
    assert committed == BUILT[name], f"docs/assets/{name} is stale"
    assert "prefers-reduced-motion" in committed


def test_readme_links_carry_the_current_fingerprint():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, text in BUILT.items():
        assert f"docs/assets/{name}?v={assets.fingerprint(text)}" in readme, (
            f"README links an old {name}: run python scripts/make_readme_assets.py")


def test_the_three_fits_show_the_apps_real_verdicts():
    svg = BUILT["fits.svg"]
    chips = re.findall(r">(bias|near the noise floor|variance|a reasonable fit)</text>", svg)
    assert chips == ["bias", "near the noise floor", "variance"]


def test_the_sweep_labels_match_the_apps_choice():
    import numpy as np

    from model_lab.evaluate import degree_sweep
    x, y, (tr, va, _) = assets.demo()
    s = degree_sweep(np.asarray(x), np.asarray(y), tr, va)
    assert f"training picks {s['chosen_by_training']}" in BUILT["sweep.svg"]
    assert f"validation picks {s['chosen_by_validation']}" in BUILT["sweep.svg"]
