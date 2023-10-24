import io
import json
import unittest
from contextlib import redirect_stdout

from src.music_classifier.cli import main


class TestCLI(unittest.TestCase):
    def test_genres_and_samples_commands(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["genres"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(json.loads(buf.getvalue())["genres"]), 10)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["samples"])
        self.assertEqual(rc2, 0)
        self.assertIn("blues.00094.wav", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
