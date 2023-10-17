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


    def test_resize_spectrogram_and_invalid_stride(self):
        with self.assertRaises(ValueError):
            AudioPreprocessor(chunk_duration=2, overlap_duration=2)

        spec = np.random.rand(128, 87).astype(np.float32)
        resized = AudioPreprocessor.resize_spectrogram(spec, (150, 150))
        self.assertEqual(resized.shape, (150, 150, 1))


if __name__ == "__main__":
    unittest.main()
