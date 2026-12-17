"""Tests for action selection and flicker reduction."""

import unittest

from core.action_recognizer import ActionRecognizer


class ActionRecognizerTests(unittest.TestCase):
    def test_waits_for_enough_matching_frames(self):
        recognizer = ActionRecognizer(window_size=3, minimum_votes=2)

        self.assertEqual(recognizer.recognize("thumbs_up", None), "neutral")
        self.assertEqual(recognizer.recognize("thumbs_up", None), "thumbs_up")

    def test_hand_gesture_takes_priority_over_face_action(self):
        recognizer = ActionRecognizer(window_size=1, minimum_votes=1)

        self.assertEqual(
            recognizer.recognize("peace_sign", "mouth_open"), "peace_sign"
        )

    def test_returns_to_neutral_after_action_disappears(self):
        recognizer = ActionRecognizer(window_size=3, minimum_votes=2)
        recognizer.recognize("fist", None)
        self.assertEqual(recognizer.recognize("fist", None), "fist")

        recognizer.recognize(None, None)
        self.assertEqual(recognizer.recognize(None, None), "neutral")

    def test_rejects_invalid_smoothing_settings(self):
        with self.assertRaises(ValueError):
            ActionRecognizer(window_size=2, minimum_votes=3)


if __name__ == "__main__":
    unittest.main()
