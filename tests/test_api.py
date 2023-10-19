import io
import unittest
from unittest.mock import MagicMock
import numpy as np

from src.music_classifier.app import create_app
from src.music_classifier.config import Config


class TestMusicClassifierAPI(unittest.TestCase):
    def setUp(self):
        self.mock_prep = MagicMock()
        self.mock_prep.validate_filename.side_effect = lambda f: f if f.endswith(".wav") else (_ for _ in ()).throw(ValueError("bad"))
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

        r_genres = self.client.get("/genres")
        self.assertEqual(r_genres.status_code, 200)
        self.assertEqual(len(r_genres.get_json()["genres"]), 10)


if __name__ == "__main__":
    unittest.main()
