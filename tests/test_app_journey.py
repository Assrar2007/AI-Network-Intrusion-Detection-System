"""Headless end-to-end run of the Streamlit app with streamlit.testing.

Drives the real user journey - generate synthetic data, train with
resampling, analyse a flow, export - and checks that nothing raises and that
the synthetic notice is never lost along the way.
"""

import pathlib

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


def _goto(at, page):
    at.sidebar.radio[0].set_value(page).run(timeout=180)
    assert not at.exception, [e.message for e in at.exception]


def _text(at) -> str:
    parts = []
    for kind in ("warning", "info", "caption", "markdown", "error", "success"):
        parts += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(parts)


@pytest.fixture(scope="module")
def trained_app():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    _goto(at, "1. Data")
    at.number_input[0].set_value(1500)
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    _goto(at, "3. Train & evaluate")
    next(b for b in at.button if "Train" in b.label).click().run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def test_training_shows_resampling_baselines_and_synthetic_notice(trained_app):
    at = trained_app
    text = _text(at)
    assert "synthetic demo dataset" in text
    assert "Repeated resampling" in text
    assert any("Baseline comparison" in s.value for s in at.subheader)
    assert "SYNTHETIC" in text


def test_analyse_page_scores_and_flags_out_of_range(trained_app):
    at = trained_app
    _goto(at, "4. Analyse a flow")
    at.number_input[0].set_value(10_000_000.0)
    next(b for b in at.button if "Score" in b.label).click().run()
    assert not at.exception
    text = _text(at)
    assert "outside familiar data" in text
    assert "not a probability" in text


def test_export_page_renders_with_synthetic_marking(trained_app):
    at = trained_app
    _goto(at, "5. Export")
    assert not at.exception
    code = "\n".join(c.value for c in at.code)
    assert "SYNTHETIC" in code and "Repeated resampling" in code


def test_other_pages_render(trained_app):
    for page in ("Overview", "2. Explore", "About & limitations"):
        _goto(trained_app, page)
