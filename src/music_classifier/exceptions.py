"""Domain exception hierarchy for Music Genre Classification."""


class MusicClassifierError(Exception):
    """Base error for music classification service."""

    def __init__(self, message: str, status_code: int = 400, code: str = "classifier_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class InvalidAudioError(MusicClassifierError):
    """Raised when an uploaded audio file is missing, empty, or unsupported."""

    def __init__(self, message: str):
        super().__init__(message=message, status_code=400, code="invalid_audio")


class ModelLoadError(MusicClassifierError):
    """Raised when the trained Keras/H5 model cannot be found or loaded."""

    def __init__(self, message: str):
        super().__init__(message=message, status_code=503, code="model_unavailable")
