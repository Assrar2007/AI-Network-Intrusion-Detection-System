"""Checks on the Streamlit layer that do not need a browser."""

import ast
import pathlib

import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"


def test_app_module_imports():
    """Importing app.py runs its Streamlit setup without a server."""
    import importlib

    module = importlib.import_module("app")
    assert hasattr(module, "main")
    assert module.PAGES[0] == "Overview"


def test_every_page_has_a_handler():
    import app

    source = APP.read_text(encoding="utf-8")
    tree = ast.parse(source)
    defined = {
        node.name for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("page_")
    }
    assert len(defined) == len(app.PAGES)


def test_app_states_plainly_that_it_is_not_a_monitor():
    source = APP.read_text(encoding="utf-8").lower()
    assert "does not capture packets" in source
    assert "not a network monitor" in source


def test_no_packet_capture_dependency_is_used():
    source = APP.read_text(encoding="utf-8")
    for forbidden in ("scapy", "pyshark", "socket.socket", "pcap", "sniff("):
        assert forbidden not in source


def test_requirements_pin_only_what_is_imported():
    root = APP.parent
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    names = {
        line.split("==")[0].split(">=")[0].strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {"streamlit", "pandas", "numpy", "scikit-learn"} <= names
    # matplotlib and seaborn were dropped in favour of Altair, which ships
    # with Streamlit.
    assert "seaborn" not in names


def test_standing_disclaimers_are_warnings_not_errors():
    """Red read as a failure to the first person who opened the deployed app.

    The disclaimers are permanent notices, so they use st.warning. Genuine
    failures and the attack prediction keep st.error.
    """
    source = APP.read_text(encoding="utf-8")
    assert 'st.warning(\n        "**Not a network monitor' in source
    assert 'st.warning("**This is not a security product.**' in source
    assert "st.error(\n        \"**Not a network monitor" not in source


def test_attack_prediction_still_uses_an_error_style():
    """That one IS a result the reader should notice, not a disclaimer."""
    source = APP.read_text(encoding="utf-8")
    assert "st.error(headline)" in source
