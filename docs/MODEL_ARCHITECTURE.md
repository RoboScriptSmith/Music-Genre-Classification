# CNN Model & Audio Preprocessing Architecture

## Audio Segmentation
1. Uploaded audio clips are loaded at native sample rate via `librosa.load(file_path, sr=None)`.
2. Each waveform is segmented into **4-second chunks** with **2-second overlap** (`50%` overlap). Short clips under 4 seconds are zero-padded cleanly.
3. Each chunk is converted to a Mel-spectrogram and resized to `(150, 150, 1)`.

## Classification & Aggregation
- Trained Keras CNN (`Trained_model.keras` / `Trained_model.h5`) predicts softmax probabilities across 10 GTZAN genres (`blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`).
- Chunk votes are aggregated via majority voting with mean-probability tie breaking in `GenrePredictor.aggregate_probabilities`.
