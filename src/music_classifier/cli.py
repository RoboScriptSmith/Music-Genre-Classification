"""Command-line interface for Music Genre Classification."""

import argparse
import json
import os
import sys
from typing import List, Optional

from src.music_classifier.audio import AudioPreprocessor
from src.music_classifier.config import GENRE_CLASSES, get_config
from src.music_classifier.exceptions import MusicClassifierError
from src.music_classifier.model import GenrePredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="music-classifier", description="Music Genre Classifier CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("genres", help="List supported music genres")
    sub.add_parser("samples", help="List bundled sample audio files")

    pred_p = sub.add_parser("predict", help="Predict genre for a local audio file")
    pred_p.add_argument("file", help="Path to audio file")

    serve_p = sub.add_parser("serve", help="Run the Flask server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=5000)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = get_config()

    if args.command == "genres":
        print(json.dumps({"genres": list(GENRE_CLASSES)}))
        return 0

    if args.command == "samples":
        files = sorted(os.listdir(cfg.samples_dir)) if os.path.isdir(cfg.samples_dir) else []
        print(json.dumps({"samples": files}))
        return 0

    if args.command == "predict":
        try:
            prep = AudioPreprocessor()
            prep.validate_filename(args.file)
            pred = GenrePredictor(cfg.model_path, cfg.fallback_model_path)
            result = pred.predict(prep.preprocess_file(args.file))
            print(json.dumps(result, indent=2))
            return 0
        except MusicClassifierError as exc:
            print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)
            return 2

    if args.command == "serve":
        from src.music_classifier.app import app

        app.run(host=args.host, port=args.port, debug=False)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
