import os
import unittest
from unittest.mock import patch

from src.music_classifier.config import GENRE_CLASSES, get_config


class TestConfig(unittest.TestCase):
    def test_genre_classes_and_env_overrides(self):
        self.assertEqual(len(GENRE_CLASSES), 10)
        with patch.dict(os.environ, {"MAX_CONTENT_LENGTH_MB": "10", "MODEL_PATH": "custom.keras"}, clear=False):
            cfg = get_config()
            self.assertEqual(cfg.max_content_length_mb, 10)
            self.assertEqual(cfg.model_path, "custom.keras")


if __name__ == "__main__":
    unittest.main()
