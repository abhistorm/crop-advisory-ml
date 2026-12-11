"""Crop recommendation + advisory from soil and weather features."""

from .data import generate_dataset, CROPS, FEATURES
from .model import SoftmaxRegression
from .advisory import advise

__all__ = ["generate_dataset", "CROPS", "FEATURES", "SoftmaxRegression",
           "advise"]
__version__ = "1.0.0"
