"""Tests for the MediaPipe version and API guard."""

import unittest
from types import SimpleNamespace

from detectors.mediapipe_compat import check_mediapipe_compatibility


class MediaPipeCompatibilityTests(unittest.TestCase):
    def test_accepts_supported_legacy_solutions_api(self):
        module = SimpleNamespace(
            __version__="0.10.21",
            solutions=SimpleNamespace(hands=object(), face_mesh=object()),
        )

        check_mediapipe_compatibility(module)

    def test_rejects_version_outside_supported_range(self):
        module = SimpleNamespace(
            __version__="0.11.0",
            solutions=SimpleNamespace(hands=object(), face_mesh=object()),
        )

        with self.assertRaisesRegex(RuntimeError, "not supported"):
            check_mediapipe_compatibility(module)

    def test_rejects_missing_solutions_api(self):
        module = SimpleNamespace(__version__="0.10.21")

        with self.assertRaisesRegex(RuntimeError, "does not include"):
            check_mediapipe_compatibility(module)


if __name__ == "__main__":
    unittest.main()
