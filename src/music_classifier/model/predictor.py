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


    def resolve_model_path(self) -> str:
        """Return the first existing model path or raise ModelLoadError."""
        for candidate in (self.model_path, self.fallback_model_path):
            if candidate and os.path.exists(candidate):
                return candidate
        raise ModelLoadError(
            f"No trained model found at '{self.model_path}' or '{self.fallback_model_path}'."
        )

    def load_model(self) -> Any:
        """Lazily load TensorFlow/Keras model into memory."""
        if self._model is not None:
            return self._model
        resolved = self.resolve_model_path()
        try:
            import tensorflow as tf

            self._model = tf.keras.models.load_model(resolved)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model from '{resolved}': {exc}") from exc
        return self._model
