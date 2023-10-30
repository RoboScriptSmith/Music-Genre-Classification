# Music Genre Classification REST API

## Endpoints

### `GET /health`
Returns service health, model file availability, and supported genre count.

### `GET /genres`
Returns the 10 supported GTZAN genre labels.

### `GET /samples`
Lists bundled `.wav` demo clips under `uploads/`.

### `POST /predict`
Multipart form upload (`file`) returning `prediction`, `confidence`, `chunks_analyzed`, `top_genres`, and `all_scores`.

### `POST /predict/sample/<filename>`
Runs prediction directly on a bundled sample clip.
