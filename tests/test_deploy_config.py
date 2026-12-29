"""Checks on the deployment configuration.

These are cheap guards against the two ways a deploy config rots: a setting
drifting out of step with the application code, and a dependency pin that
cannot actually be installed on the target Python.
"""

import pathlib
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".streamlit" / "config.toml"
REQUIREMENTS = ROOT / "requirements.txt"

#: Streamlit Community Cloud's default interpreter, per its deploy docs.
TARGET_PYTHON = (3, 12)


@pytest.fixture(scope="module")
def config() -> dict:
    assert CONFIG.exists(), "the deployed app needs .streamlit/config.toml"
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))


def test_config_is_valid_toml(config):
    assert set(config) >= {"server", "browser", "client", "theme"}


def test_server_runs_headless(config):
    assert config["server"]["headless"] is True


def test_upload_limit_matches_the_applications_own_limit(config):
    from nids.validation import MAX_FILE_BYTES

    configured_mb = config["server"]["maxUploadSize"]
    app_mb = MAX_FILE_BYTES / 1_000_000
    assert configured_mb == pytest.approx(app_mb), (
        "server.maxUploadSize and nids.validation.MAX_FILE_BYTES disagree, so "
        "the uploader and the validator would report different limits"
    )


def test_security_defaults_are_set_explicitly(config):
    assert config["server"]["enableXsrfProtection"] is True
    assert config["server"]["enableCORS"] is True


def test_usage_statistics_are_not_gathered(config):
    assert config["browser"]["gatherUsageStats"] is False


def test_tracebacks_are_hidden_from_viewers(config):
    assert config["client"]["showErrorDetails"] == "none"


def test_no_runtime_txt_is_shipped():
    """Community Cloud selects Python in its UI, not from a file.

    Shipping a runtime.txt would imply a guarantee the platform does not
    honour, so the README documents the dropdown instead.
    """
    assert not (ROOT / "runtime.txt").exists()


def test_only_one_dependency_file_is_present():
    """Community Cloud reads several, in precedence order; having more than
    one makes the resolved environment ambiguous."""
    competing = ["uv.lock", "Pipfile", "environment.yml", "pyproject.toml"]
    present = [name for name in competing if (ROOT / name).exists()]
    assert present == [], f"remove {present}; this repository uses requirements.txt"


def _pins() -> dict[str, str]:
    pins = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


def test_every_runtime_dependency_is_pinned_exactly():
    pins = _pins()
    assert {"streamlit", "pandas", "numpy", "scikit-learn", "tabulate"} <= set(pins)
    for name, version in pins.items():
        assert version and version[0].isdigit(), f"{name} has a strange pin"


def test_pinned_versions_match_what_is_installed():
    """The pins claim to be 'the versions this was tested against'."""
    import importlib.metadata as metadata

    for name, pinned in _pins().items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            pytest.skip(f"{name} is not installed in this environment")
        assert installed == pinned, (
            f"requirements.txt pins {name}=={pinned} but {installed} is "
            "installed; the pin no longer records a tested version"
        )
