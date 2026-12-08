import unittest

from image_mcp.server import _format_progress_line


class CliProgressTests(unittest.TestCase):
    def test_known_progress_shows_percentage(self):
        line = _format_progress_line("Downloading model", 50, 100, 0)

        self.assertIn("50%", line)
        self.assertIn("Downloading model", line)
        self.assertIn("[##########----------]", line)

    def test_unknown_progress_uses_moving_indicator(self):
        first = _format_progress_line("Building backend", None, None, 0)
        second = _format_progress_line("Building backend", None, None, 1)

        self.assertIn("Building backend", first)
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
