"""
fivedreg package.

Data loading, model definition and utilities for 5D regression.
"""

from .data import DataSplits, load_dataset, split_and_standardize
from .model import MLPConfig, MLPRegressor

__all__ = [
    "DataSplits",
    "load_dataset",
    "split_and_standardize",
    "MLPConfig",
    "MLPRegressor",
]
