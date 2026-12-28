"""Loading of CSV uploads and generation of the synthetic demo dataset.

NOTHING in this module observes a network. The "demo" dataset is drawn from
hand-written probability distributions; it exists so the UI can be explored
without a real dataset, and its results say nothing about real intrusion
detection.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import GENERIC_SCHEMA, NSLKDD_HEADER, FlowSchema, detect_schema

SYNTHETIC_DATASET_NAME = "Synthetic demo (generated, not real traffic)"


@dataclass(frozen=True)
class LoadedData:
    """A table plus where it came from."""

    frame: pd.DataFrame
    source_name: str
    schema: FlowSchema
    is_synthetic: bool


def read_csv_bytes(
    raw: bytes,
    *,
    source_name: str,
    header: str | None = "infer",
    column_names: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Parse CSV bytes into a DataFrame without writing anything to disk.

    `column_names` supplies a header for headerless exports (for example the
    NSL-KDD text files). Low-memory parsing is disabled so dtypes are inferred
    consistently across chunks.
    """
    buffer = io.BytesIO(raw)
    frame = pd.read_csv(
        buffer,
        header=None if column_names is not None else header,
        names=column_names,
        nrows=nrows,
        skipinitialspace=True,
        low_memory=False,
    )
    frame.attrs["source_name"] = source_name
    return frame


def nslkdd_header() -> list[str]:
    """Column names for headerless NSL-KDD files."""
    return list(NSLKDD_HEADER)


def load_upload(
    raw: bytes,
    *,
    source_name: str,
    schema_key: str | None = None,
    headerless_nslkdd: bool = False,
) -> LoadedData:
    """Read an uploaded file and attach the schema it matches."""
    from .schema import get_schema

    names = nslkdd_header() if headerless_nslkdd else None
    frame = read_csv_bytes(raw, source_name=source_name, column_names=names)
    schema = (
        get_schema(schema_key) if schema_key else detect_schema(frame.columns)
    )
    return LoadedData(frame, source_name, schema, is_synthetic=False)


# --------------------------------------------------------------------------
# Synthetic demo data
# --------------------------------------------------------------------------

SYNTHETIC_FEATURES: tuple[str, ...] = (
    "destination_port",
    "flow_duration",
    "total_fwd_packets",
    "total_backward_packets",
    "packet_length_mean",
    "flow_bytes_per_s",
    "fwd_iat_mean",
    "active_mean",
)


def generate_synthetic(
    n_samples: int = 6000,
    attack_fraction: float = 0.25,
    *,
    difficulty: float = 1.5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Draw a synthetic, clearly-labelled demo table.

    Benign and attack rows come from different parameterisations of the same
    distributions, with `difficulty` scaling the noise added to the attack
    class (higher = more overlap = a harder, less flattering problem).

    These numbers are invented. They are not sampled from, fitted to, or
    validated against any capture of real network traffic, and a model's score
    on them is not evidence about real intrusion detection.
    """
    if not 0 < attack_fraction < 1:
        raise ValueError("attack_fraction must be strictly between 0 and 1")
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")

    rng = np.random.default_rng(random_state)
    n_attack = int(round(n_samples * attack_fraction))
    n_benign = n_samples - n_attack
    noise = max(difficulty, 0.0)

    def jitter(scale: float, size: int) -> np.ndarray:
        return rng.normal(0.0, scale * noise, size)

    common_ports = np.array([80, 443, 22, 53, 123, 3389, 8080, 25])
    benign = pd.DataFrame({
        "destination_port": np.where(
            rng.random(n_benign) < 0.15,
            rng.integers(1024, 65535, n_benign),
            rng.choice(common_ports, n_benign,
                       p=[.34, .34, .06, .1, .04, .04, .05, .03]),
        ),
        "flow_duration": rng.lognormal(10.5, 1.2, n_benign) + jitter(5e3, n_benign),
        "total_fwd_packets": rng.lognormal(2.1, 0.9, n_benign) + jitter(3, n_benign),
        "total_backward_packets": rng.lognormal(2.0, 0.9, n_benign) + jitter(3, n_benign),
        "packet_length_mean": rng.normal(620, 240, n_benign),
        "flow_bytes_per_s": rng.lognormal(7.5, 1.4, n_benign),
        "fwd_iat_mean": rng.lognormal(8.0, 1.5, n_benign),
        "active_mean": rng.lognormal(5.0, 1.6, n_benign),
    })
    benign["label"] = 0

    attack = pd.DataFrame({
        "destination_port": np.where(
            rng.random(n_attack) < 0.4,
            rng.choice(common_ports, n_attack),
            rng.integers(1, 65535, n_attack),
        ),
        "flow_duration": rng.lognormal(7.5, 1.6, n_attack) + jitter(5e3, n_attack),
        "total_fwd_packets": rng.lognormal(4.2, 1.1, n_attack) + jitter(20, n_attack),
        "total_backward_packets": rng.lognormal(1.2, 1.0, n_attack) + jitter(20, n_attack),
        "packet_length_mean": rng.normal(180, 160, n_attack) + jitter(200, n_attack),
        "flow_bytes_per_s": rng.lognormal(9.5, 1.8, n_attack),
        "fwd_iat_mean": rng.lognormal(5.5, 1.7, n_attack),
        "active_mean": rng.lognormal(3.0, 1.8, n_attack),
    })
    attack["label"] = 1

    frame = pd.concat([benign, attack], ignore_index=True)
    frame = frame.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    frame["destination_port"] = frame["destination_port"].clip(1, 65535).round().astype("int64")
    for col in ("total_fwd_packets", "total_backward_packets"):
        frame[col] = frame[col].clip(lower=0).round().astype("int64")
    for col in ("flow_duration", "packet_length_mean", "flow_bytes_per_s",
                "fwd_iat_mean", "active_mean"):
        frame[col] = frame[col].clip(lower=0).round(3)

    frame["label"] = frame["label"].map({0: "BENIGN", 1: "SYNTHETIC-ATTACK"})
    return frame[list(SYNTHETIC_FEATURES) + ["label"]]


def load_synthetic(**kwargs) -> LoadedData:
    frame = generate_synthetic(**kwargs)
    return LoadedData(
        frame,
        SYNTHETIC_DATASET_NAME,
        GENERIC_SCHEMA,
        is_synthetic=True,
    )
