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


    def aggregate_probabilities(self, probs: np.ndarray, top_k: int = 3) -> Dict[str, object]:
        """Aggregate per-chunk softmax probabilities into genre prediction and confidence."""
        if probs is None or len(probs) == 0:
            raise ValueError("Model prediction probabilities cannot be empty")
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]

        chunk_votes = np.argmax(arr, axis=1)
        mean_probs = np.mean(arr, axis=0)
        total = float(np.sum(mean_probs))
        if total > 0:
            mean_probs = mean_probs / total

        unique_idx, counts = np.unique(chunk_votes, return_counts=True)
        max_count = np.max(counts)
        tied = unique_idx[counts == max_count]
        best_idx = int(tied[np.argmax(mean_probs[tied])])

        ranked_indices = np.argsort(mean_probs)[::-1]
        scores = {
            self.classes[i]: round(float(mean_probs[i]) * 100.0, 2)
            for i in ranked_indices
        }
        top_genres = [
            {"genre": self.classes[i], "confidence": round(float(mean_probs[i]) * 100.0, 2)}
            for i in ranked_indices[: max(1, top_k)]
        ]
        return {
            "prediction": self.classes[best_idx],
            "confidence": round(float(mean_probs[best_idx]) * 100.0, 2),
            "chunks_analyzed": int(arr.shape[0]),
            "top_genres": top_genres,
            "all_scores": scores,
        }


    def predict(self, batch: np.ndarray, top_k: int = 3) -> Dict[str, object]:
        """Run model inference on a preprocessed spectrogram batch."""
        model = self.load_model()
        raw_probs = model.predict(batch, verbose=0)
        return self.aggregate_probabilities(raw_probs, top_k=top_k)
