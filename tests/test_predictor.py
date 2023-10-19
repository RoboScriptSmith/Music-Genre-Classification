import unittest
import numpy as np

from src.music_classifier.exceptions import ModelLoadError
from src.music_classifier.model.predictor import GenrePredictor


class TestGenrePredictor(unittest.TestCase):
    def test_aggregate_probabilities_and_tie_break(self):
        predictor = GenrePredictor(classes=["blues", "jazz", "rock"])
        # 2 chunks: chunk 0 votes rock (0.8), chunk 1 votes jazz (0.6) -> tie on votes, rock has higher mean prob
        probs = np.array([
            [0.05, 0.15, 0.80],
            [0.10, 0.60, 0.30],
        ])
        res = predictor.aggregate_probabilities(probs, top_k=2)
        self.assertEqual(res["prediction"], "rock")
        self.assertEqual(res["chunks_analyzed"], 2)
        self.assertEqual(len(res["top_genres"]), 2)


    def test_missing_model_path_raises_model_load_error(self):
        predictor = GenrePredictor("nonexistent_a.keras", "nonexistent_b.h5")
        with self.assertRaises(ModelLoadError):
            predictor.resolve_model_path()


if __name__ == "__main__":
    unittest.main()
