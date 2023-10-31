# Music Genre Classification

Deep learning audio genre classification web service powered by **Mel-spectrogram CNNs (TensorFlow/Keras)**, **Librosa**, and **Flask**.

## Supported Genres
`blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`

## Project Structure

```text
├── Trained_model.keras             # Pre-trained Keras CNN model
├── Trained_model.h5                # Legacy HDF5 model fallback
├── Train_music_classification.ipynb
├── test_musicclassification.ipynb
├── uploads/                        # Bundled GTZAN sample .wav clips
├── docs/
│   ├── API.md
│   └── MODEL_ARCHITECTURE.md
├── src/music_classifier/
│   ├── audio/preprocessor.py       # Overlapping chunking & Mel-spectrogram prep
│   ├── model/predictor.py          # Lazy model loading & vote/confidence aggregation
│   ├── templates/index.html        # Web UI
│   ├── static/                     # CSS & JS assets
│   ├── app.py                      # Flask app factory & REST routes
│   ├── config.py                   # Environment-driven Config
│   └── cli.py                      # CLI runner
└── tests/                          # Unit & Flask integration tests
```

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`
2. Run the web server: `python app.py`
3. Run tests: `python -m unittest discover -s tests -v`
