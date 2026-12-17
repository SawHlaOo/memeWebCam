"""Tests for the hand landmark-to-gesture rules."""

import unittest
from types import SimpleNamespace

from detectors.hand_detector import HandDetector


class HandDetectorTests(unittest.TestCase):
    @staticmethod
    def make_landmarks(extended_fingers=(), thumbs_up=False):
        """Build a simple landmark arrangement for the classifier."""
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
        finger_points = {
            "index": (8, 6, 5),
            "middle": (12, 10, 9),
            "ring": (16, 14, 13),
            "pinky": (20, 18, 17),
        }
        for name, (tip, pip, mcp) in finger_points.items():
            landmarks[mcp] = SimpleNamespace(x=0.5, y=0.6)
            landmarks[pip] = SimpleNamespace(x=0.5, y=0.5)
            tip_y = 0.3 if name in extended_fingers else 0.7
            landmarks[tip] = SimpleNamespace(x=0.5, y=tip_y)

        landmarks[3] = SimpleNamespace(x=0.4, y=0.5)
        landmarks[4] = SimpleNamespace(
            x=0.8 if thumbs_up else 0.41,
            y=0.2 if thumbs_up else 0.51,
        )
        landmarks[5] = SimpleNamespace(x=0.5, y=0.6)
        return landmarks

    @staticmethod
    def make_heart_hand(wrist_x, index_x, thumb_x):
        """Build landmarks representing one side of a two-hand heart."""
        landmarks = [SimpleNamespace(x=wrist_x, y=0.8) for _ in range(21)]
        landmarks[8] = SimpleNamespace(x=index_x, y=0.3)
        landmarks[4] = SimpleNamespace(x=thumb_x, y=0.55)
        return landmarks

    def test_recognizes_all_supported_gestures(self):
        classifier = object.__new__(HandDetector)
        examples = (
            (self.make_landmarks(thumbs_up=True), "thumbs_up"),
            (self.make_landmarks(("index", "middle")), "peace_sign"),
            (
                self.make_landmarks(("index", "middle", "ring", "pinky")),
                "open_palm",
            ),
            (self.make_landmarks(), "fist"),
            (self.make_landmarks(("index",)), "pointing_finger"),
        )

        for landmarks, expected in examples:
            with self.subTest(expected=expected):
                self.assertEqual(classifier._classify_hand(landmarks), expected)

    def test_returns_none_for_an_unmapped_hand_shape(self):
        classifier = object.__new__(HandDetector)
        landmarks = self.make_landmarks(("index", "ring"))

        self.assertIsNone(classifier._classify_hand(landmarks))

    def test_recognizes_pointing_finger_when_hand_is_rotated_sideways(self):
        classifier = object.__new__(HandDetector)
        landmarks = self.make_landmarks(("index",))
        landmarks[5] = SimpleNamespace(x=0.3, y=0.5)
        landmarks[6] = SimpleNamespace(x=0.5, y=0.5)
        landmarks[8] = SimpleNamespace(x=0.7, y=0.5)

        self.assertEqual(classifier._classify_hand(landmarks), "pointing_finger")

    def test_does_not_count_a_bent_index_finger_as_pointing(self):
        classifier = object.__new__(HandDetector)
        landmarks = self.make_landmarks()
        landmarks[5] = SimpleNamespace(x=0.3, y=0.5)
        landmarks[6] = SimpleNamespace(x=0.5, y=0.5)
        landmarks[8] = SimpleNamespace(x=0.4, y=0.5)

        self.assertNotEqual(classifier._classify_hand(landmarks), "pointing_finger")

    def test_recognizes_finger_heart_when_thumb_and_index_tips_touch(self):
        classifier = object.__new__(HandDetector)
        landmarks = self.make_landmarks()
        landmarks[4] = SimpleNamespace(x=0.435, y=0.33)
        landmarks[8] = SimpleNamespace(x=0.5, y=0.3)

        self.assertEqual(classifier._classify_hand(landmarks), "finger_heart")

    def test_recognizes_finger_heart_for_a_small_hand_far_from_camera(self):
        landmarks = self.make_landmarks()
        landmarks[0] = SimpleNamespace(x=0.5, y=0.45)
        landmarks[9] = SimpleNamespace(x=0.5, y=0.52)
        landmarks[4] = SimpleNamespace(x=0.545, y=0.45)
        landmarks[8] = SimpleNamespace(x=0.5, y=0.45)

        self.assertTrue(HandDetector._is_finger_heart(landmarks))

    def test_does_not_recognize_finger_heart_when_tips_are_separate(self):
        classifier = object.__new__(HandDetector)
        landmarks = self.make_landmarks()
        landmarks[4] = SimpleNamespace(x=0.41, y=0.51)
        landmarks[8] = SimpleNamespace(x=0.5, y=0.3)

        self.assertNotEqual(classifier._classify_hand(landmarks), "finger_heart")

    def test_does_not_mistake_an_extended_pointing_finger_for_finger_heart(self):
        landmarks = self.make_landmarks(("index",))
        landmarks[4] = SimpleNamespace(x=0.4, y=0.7)
        landmarks[8] = SimpleNamespace(x=0.5, y=0.3)

        self.assertFalse(HandDetector._is_finger_heart(landmarks))

    def test_recognizes_two_hands_forming_a_heart(self):
        left_hand = self.make_heart_hand(0.25, 0.48, 0.49)
        right_hand = self.make_heart_hand(0.75, 0.52, 0.51)

        self.assertTrue(HandDetector._is_heart_hands(left_hand, right_hand))

    def test_rejects_hands_that_do_not_form_a_heart(self):
        left_hand = self.make_heart_hand(0.25, 0.35, 0.38)
        right_hand = self.make_heart_hand(0.75, 0.65, 0.62)

        self.assertFalse(HandDetector._is_heart_hands(left_hand, right_hand))


if __name__ == "__main__":
    unittest.main()
