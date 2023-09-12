"""Configuration management for Music Genre Classification."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

GENRE_CLASSES = (
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
)

ALLOWED_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac", ".m4a")


@dataclass(frozen=True)
class Config:
    """Immutable application settings."""

    model_path: str = "Trained_model.keras"
    fallback_model_path: str = "Trained_model.h5"
    upload_dir: str = "tmp_uploads"
    samples_dir: str = "uploads"
    max_content_length_mb: int = 25
    chunk_duration_sec: int = 4
    overlap_duration_sec: int = 2
    target_shape: tuple[int, int] = (150, 150)
    log_level: str = "INFO"


def get_config() -> Config:
    """Build Config from environment variables with safe defaults."""
    max_mb = max(1, int(os.getenv("MAX_CONTENT_LENGTH_MB", "25")))
    return Config(
        model_path=os.getenv("MODEL_PATH", "Trained_model.keras"),
        fallback_model_path=os.getenv("FALLBACK_MODEL_PATH", "Trained_model.h5"),
        upload_dir=os.getenv("UPLOAD_DIR", "tmp_uploads"),
        samples_dir=os.getenv("SAMPLES_DIR", "uploads"),
        max_content_length_mb=max_mb,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
