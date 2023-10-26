import io
import unittest
from unittest.mock import MagicMock
import numpy as np

from src.music_classifier.app import create_app
from src.music_classifier.audio.preprocessor import AudioPreprocessor
from src.music_classifier.config import Config


class TestMusicClassifierAPI(unittest.TestCase):
    def setUp(self):
        self.mock_prep = MagicMock()
        self.mock_prep.validate_filename.side_effect = AudioPreprocessor.validate_filename
        self.mock_prep.preprocess_file.return_value = np.zeros((2, 150, 150, 1), dtype=np.float32)

        self.mock_pred = MagicMock()
        self.mock_pred.predict.return_value = {
            "prediction": "jazz",
            "confidence": 91.5,
            "chunks_analyzed": 2,
            "top_genres": [{"genre": "jazz", "confidence": 91.5}],
            "all_scores": {"jazz": 91.5},
        }
        self.app = create_app(
            config=Config(samples_dir="uploads"),
            predictor=self.mock_pred,
            preprocessor=self.mock_prep,
        )
        self.client = self.app.test_client()

    def test_index_health_and_genres(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["status"], "healthy")
        self.assertEqual(r_health.headers.get("Access-Control-Allow-Origin"), "*")

        r_genres = self.client.get("/genres")
        self.assertEqual(r_genres.status_code, 200)
        self.assertEqual(len(r_genres.get_json()["genres"]), 10)


    def test_predict_validation_errors(self):
        no_file = self.client.post("/predict")
        self.assertEqual(no_file.status_code, 400)

        bad_ext = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b"hello"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)
        self.assertEqual(bad_ext.get_json()["error"], "invalid_audio")


    def test_predict_and_samples_endpoints(self):
        res = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b"RIFF....WAVE"), "demo.wav")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["prediction"], "jazz")

        samples = self.client.get("/samples")
        self.assertEqual(samples.status_code, 200)
        self.assertGreater(samples.get_json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
