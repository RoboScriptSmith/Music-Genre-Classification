"""Flask application factory and REST endpoints for Music Genre Classification."""

import os
from typing import Optional
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from src.music_classifier.audio import AudioPreprocessor
from src.music_classifier.config import Config, GENRE_CLASSES, get_config
from src.music_classifier.exceptions import InvalidAudioError, MusicClassifierError
from src.music_classifier.logging_config import configure_logging, get_logger
from src.music_classifier.model import GenrePredictor

logger = get_logger(__name__)


def create_app(
    config: Optional[Config] = None,
    predictor: Optional[GenrePredictor] = None,
    preprocessor: Optional[AudioPreprocessor] = None,
) -> Flask:
    """Create and configure the Flask application."""
    cfg = config or get_config()
    configure_logging(cfg.log_level)

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_content_length_mb * 1024 * 1024

    app_predictor = predictor or GenrePredictor(
        model_path=cfg.model_path,
        fallback_model_path=cfg.fallback_model_path,
    )
    app_preprocessor = preprocessor or AudioPreprocessor(
        chunk_duration=cfg.chunk_duration_sec,
        overlap_duration=cfg.overlap_duration_sec,
        target_shape=cfg.target_shape,
    )

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    @app.route("/health", methods=["GET"])
    def health():
        model_ready = any(
            os.path.exists(p) for p in (cfg.model_path, cfg.fallback_model_path) if p
        )
        return jsonify({
            "status": "healthy",
            "service": "Music Genre Classification API",
            "model_available": model_ready,
            "genres_count": len(GENRE_CLASSES),
        })

    @app.route("/genres", methods=["GET"])
    def list_genres():
        return jsonify({"genres": list(GENRE_CLASSES)})

    @app.route("/predict", methods=["POST"])
    def predict():
        if "file" not in request.files:
            raise InvalidAudioError("No audio file part ('file') in request.")

        uploaded = request.files["file"]
        filename = secure_filename(uploaded.filename or "")
        app_preprocessor.validate_filename(filename)

        os.makedirs(cfg.upload_dir, exist_ok=True)
        temp_path = os.path.join(cfg.upload_dir, filename)
        try:
            uploaded.save(temp_path)
            features = app_preprocessor.preprocess_file(temp_path)
            result = app_predictor.predict(features)
            return jsonify({"filename": filename, **result})
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    @app.route("/samples", methods=["GET"])
    def list_samples():
        if not os.path.isdir(cfg.samples_dir):
            return jsonify({"samples": []})
        files = sorted(
            f for f in os.listdir(cfg.samples_dir)
            if f.lower().endswith((".wav", ".mp3", ".ogg", ".flac"))
        )
        return jsonify({"samples": files, "count": len(files)})

    @app.route("/predict/sample/<path:filename>", methods=["POST"])
    def predict_sample(filename: str):
        safe = secure_filename(filename)
        sample_path = os.path.join(cfg.samples_dir, safe)
        if not os.path.isfile(sample_path):
            raise InvalidAudioError(f"Sample audio '{safe}' not found.")
        features = app_preprocessor.preprocess_file(sample_path)
        result = app_predictor.predict(features)
        return jsonify({"filename": safe, "sample": True, **result})

    @app.errorhandler(MusicClassifierError)
    def handle_domain_error(exc: MusicClassifierError):
        logger.warning("Domain error [%s]: %s", exc.code, exc.message)
        return jsonify({"error": exc.code, "detail": exc.message}), exc.status_code

    @app.errorhandler(413)
    def handle_file_too_large(_exc):
        return jsonify({
            "error": "file_too_large",
            "detail": f"File exceeds {cfg.max_content_length_mb} MB limit.",
        }), 413

    @app.after_request
    def add_cors_headers(response):
        response.headers.setdefault("Access-Control-Allow-Origin", "*")
        response.headers.setdefault("Access-Control-Allow-Headers", "Content-Type")
        return response

    return app


app = create_app()
