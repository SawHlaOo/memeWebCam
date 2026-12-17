"""Tests for loading user-supplied meme files and drawing the display panel."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.meme_manager import MemeManager


class MemeManagerTests(unittest.TestCase):
    def test_loads_image_from_action_folder_and_renders_panel(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            meme_folder = Path(temp_dir) / "thumbs_up"
            meme_folder.mkdir()
            image_path = meme_folder / "local_meme.png"
            image = np.full((40, 80, 3), (10, 100, 240), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), image))

            manager = MemeManager(Path(temp_dir))
            loaded = manager.get_meme("thumbs_up")
            panel = manager.render_panel("thumbs_up", 120, 160)

            self.assertIsNotNone(loaded)
            self.assertEqual(panel.shape, (120, 160, 3))
            self.assertEqual(manager.get_meme("fist"), None)

    def test_missing_folder_returns_labeled_empty_panel(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = MemeManager(Path(temp_dir) / "not-created")

            panel = manager.render_panel("neutral", 100, 140)

            self.assertEqual(panel.shape, (100, 140, 3))
            self.assertIsNone(manager.get_meme("neutral"))

    def test_rejects_non_positive_panel_size(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = MemeManager(Path(temp_dir))

            with self.assertRaises(ValueError):
                manager.render_panel("neutral", 0, 100)


if __name__ == "__main__":
    unittest.main()
