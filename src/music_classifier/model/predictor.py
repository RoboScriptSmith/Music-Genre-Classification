"""Lazy-loading CNN model wrapper for music genre prediction."""

import os
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from src.music_classifier.config import GENRE_CLASSES
from src.music_classifier.exceptions import ModelLoadError


class GenrePredictor:
    """Loads Trained_model.keras (or .h5 fallback) and aggregates chunk predictions."""

    def __init__(
        self,
        model_path: str = "Trained_model.keras",
        fallback_model_path: str = "Trained_model.h5",
        classes: Sequence[str] = GENRE_CLASSES,
    ):
        self.model_path = model_path
        self.fallback_model_path = fallback_model_path
        self.classes = list(classes)
        self._model: Any = None
