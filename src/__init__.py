"""
VLM Music Generation - Multi-Modal AI Framework for Music Generation

This package provides a comprehensive framework for generating music using
Vision-Language-Audio models that decompose music into multiple modalities.
"""

__version__ = "0.1.0"
__author__ = "Abu Mohammad Taief"
__email__ = "your.email@example.com"

from . import data
from . import models  
from . import preprocessing
from . import training
from . import evaluation
from . import utils

__all__ = [
    "data",
    "models", 
    "preprocessing",
    "training",
    "evaluation", 
    "utils"
]
