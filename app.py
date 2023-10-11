"""Root WSGI/Flask entry point for Music Genre Classification."""

from src.music_classifier.app import app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
