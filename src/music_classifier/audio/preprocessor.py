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
        self.chunk_duration = chunk_duration
        self.overlap_duration = overlap_duration
        self.target_shape = target_shape
