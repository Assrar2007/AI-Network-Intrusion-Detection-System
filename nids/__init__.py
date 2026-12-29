"""Leakage-safe, reproducible tooling for offline network-flow classification.

This package contains NO packet capture and NO live traffic monitoring. It
operates only on CSV files the user supplies, or on a clearly labelled
synthetic demo dataset. Nothing here has been validated for production
security use.
"""

__all__ = [
    "schema",
    "data",
    "validation",
    "preprocessing",
    "splitting",
    "training",
    "evaluation",
    "export",
    "charts",
    "diagnostics",
    "resampling",
]

__version__ = "2.1.0"
