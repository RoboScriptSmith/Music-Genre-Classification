# Changelog

## [1.0.0] - 2023-10-06
### Added
- Modular `src/music_classifier` package with `AudioPreprocessor` and `GenrePredictor`
- Flask REST API (`/health`, `/genres`, `/samples`, `/predict`, `/predict/sample/<filename>`)
- Drag-and-drop UI with confidence progress bars and sample audio selector
- CLI runner, unit/API test suite, GitHub Actions CI, and Docker setup
