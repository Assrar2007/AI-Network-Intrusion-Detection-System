import pandas as pd
import pytest

from nids.data import generate_synthetic
from nids.schema import GENERIC_SCHEMA
from nids.validation import validate_dataframe


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    return generate_synthetic(n_samples=1200, attack_fraction=0.3,
                              random_state=7)


@pytest.fixture
def clean_frame(synthetic_frame) -> pd.DataFrame:
    clean, report = validate_dataframe(synthetic_frame, GENERIC_SCHEMA)
    assert report.ok, [str(i) for i in report.errors]
    return clean
