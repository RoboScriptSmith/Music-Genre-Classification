"""Audio segmentation and Mel-spectrogram feature extraction."""

import os
from typing import List, Tuple
import numpy as np

from src.music_classifier.config import ALLOWED_EXTENSIONS
from src.music_classifier.exceptions import InvalidAudioError


class AudioPreprocessor:
    """Converts audio waveforms into overlapping Mel-spectrogram tensor batches."""

    def __init__(
        self,
        chunk_duration: int = 4,
        overlap_duration: int = 2,
        target_shape: Tuple[int, int] = (150, 150),
    ):
        if chunk_duration <= 0:
            raise ValueError("chunk_duration must be positive")
        if overlap_duration < 0 or overlap_duration >= chunk_duration:  # ensure positive stride
            raise ValueError("overlap_duration must be >= 0 and < chunk_duration")
        self.chunk_duration = chunk_duration
        self.overlap_duration = overlap_duration
        self.target_shape = target_shape

    def slice_audio(self, audio_data: np.ndarray, sample_rate: int) -> List[np.ndarray]:
        """Split 1D audio array into overlapping fixed-duration segments, padding short clips."""
        if sample_rate <= 0:
            raise InvalidAudioError("Sample rate must be positive.")
        if audio_data is None or len(audio_data) == 0:
            raise InvalidAudioError("Audio waveform is empty.")

        chunk_samples = self.chunk_duration * sample_rate
        overlap_samples = self.overlap_duration * sample_rate
        step = chunk_samples - overlap_samples

        if len(audio_data) <= chunk_samples:
            padded = np.pad(audio_data, (0, chunk_samples - len(audio_data)))
            return [padded]

        chunks: List[np.ndarray] = []
        for start in range(0, len(audio_data), step):
            end = start + chunk_samples
            chunk = audio_data[start:end]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
            chunks.append(chunk)
            if end >= len(audio_data):
                break
        return chunks


    @staticmethod
    def resize_spectrogram(spec: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """Resize a 2D Mel-spectrogram using bilinear interpolation without requiring TF at import time."""
        if spec.ndim != 2:
            raise ValueError("Expected 2D spectrogram array")
        h, w = spec.shape
        th, tw = target_shape
        row_idx = np.linspace(0, h - 1, th)
        col_idx = np.linspace(0, w - 1, tw)

        r0 = np.floor(row_idx).astype(int)
        r1 = np.minimum(r0 + 1, h - 1)
        dr = (row_idx - r0)[:, None]

        c0 = np.floor(col_idx).astype(int)
        c1 = np.minimum(c0 + 1, w - 1)
        dc = (col_idx - c0)[None, :]

        top = spec[r0][:, c0] * (1 - dc) + spec[r0][:, c1] * dc
        bot = spec[r1][:, c0] * (1 - dc) + spec[r1][:, c1] * dc
        resized = top * (1 - dr) + bot * dr
        return np.expand_dims(resized.astype(np.float32), axis=-1)


    @staticmethod
    def validate_filename(filename: str) -> str:
        """Validate that filename has a supported audio extension."""
        if not filename or not filename.strip():
            raise InvalidAudioError("No audio filename provided.")
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise InvalidAudioError(
                f"Unsupported audio format '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
        return filename

    def preprocess_file(self, file_path: str) -> np.ndarray:
        """Load an audio file from disk and return batch tensor `(N, H, W, 1)`."""
        if not os.path.exists(file_path):
            raise InvalidAudioError(f"Audio file not found: {file_path}")
        import librosa

        audio_data, sample_rate = librosa.load(file_path, sr=None)
        chunks = self.slice_audio(audio_data, int(sample_rate))
        batch = []
        for chunk in chunks:
            mel = librosa.feature.melspectrogram(y=chunk, sr=sample_rate)
            batch.append(self.resize_spectrogram(mel, self.target_shape))
        return np.array(batch, dtype=np.float32)
