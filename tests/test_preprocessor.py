import unittest
import numpy as np

from src.music_classifier.audio.preprocessor import AudioPreprocessor
from src.music_classifier.exceptions import InvalidAudioError


class TestAudioPreprocessor(unittest.TestCase):
    def test_slice_audio_short_clip_and_long_clip(self):
        prep = AudioPreprocessor(chunk_duration=4, overlap_duration=2)
        short = np.ones(1000, dtype=np.float32)
        chunks_short = prep.slice_audio(short, sample_rate=1000)
        self.assertEqual(len(chunks_short), 1)
        self.assertEqual(len(chunks_short[0]), 4000)

        long_clip = np.ones(8000, dtype=np.float32)
        chunks_long = prep.slice_audio(long_clip, sample_rate=1000)
        self.assertEqual(len(chunks_long), 3)

    def test_validate_filename_rejects_unsupported(self):
        prep = AudioPreprocessor()
        self.assertEqual(prep.validate_filename("track.wav"), "track.wav")
        with self.assertRaises(InvalidAudioError):
            prep.validate_filename("track.txt")


if __name__ == "__main__":
    unittest.main()
