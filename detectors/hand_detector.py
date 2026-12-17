"""Hand-gesture detection using MediaPipe Hands landmarks."""

from typing import Optional

import cv2
import mediapipe as mp

from config import Config
from detectors.mediapipe_compat import check_mediapipe_compatibility


class HandDetector:
    """Recognize eight basic hand shapes from one or two visible hands."""

    HEART_TIP_DISTANCE = 0.08
    FINGER_HEART_PALM_RATIO = 0.75
    MINIMUM_FINGER_HEART_TIP_DISTANCE = 0.025
    MINIMUM_WRIST_SEPARATION = 0.12

    def __init__(self, config: Config) -> None:
        """Create the Hands model with the configured confidence values."""
        check_mediapipe_compatibility(mp)
        self._detector = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=config.detection_confidence,
            min_tracking_confidence=config.tracking_confidence,
        )

    def detect(self, frame) -> Optional[str]:
        """Return a recognized gesture, or None if no supported pose is seen."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb_frame)
        if not results.multi_hand_landmarks:
            return None

        hands = results.multi_hand_landmarks
        if len(hands) >= 2 and self._is_heart_hands(
            hands[0].landmark, hands[1].landmark
        ):
            return "heart_hands"

        for hand in hands:
            gesture = self._classify_hand(hand.landmark)
            if gesture is not None:
                return gesture
        return None

    @classmethod
    def _is_heart_hands(cls, first_hand, second_hand) -> bool:
        """Recognize two hands whose index and thumb tips meet in a heart pose."""
        first_index, second_index = first_hand[8], second_hand[8]
        first_thumb, second_thumb = first_hand[4], second_hand[4]
        index_distance = cls._landmark_distance(first_index, second_index)
        thumb_distance = cls._landmark_distance(first_thumb, second_thumb)
        wrist_separation = abs(first_hand[0].x - second_hand[0].x)
        index_height = (first_index.y + second_index.y) / 2
        thumb_height = (first_thumb.y + second_thumb.y) / 2

        return (
            index_distance <= cls.HEART_TIP_DISTANCE
            and thumb_distance <= cls.HEART_TIP_DISTANCE
            and wrist_separation >= cls.MINIMUM_WRIST_SEPARATION
            and index_height < thumb_height
        )

    @staticmethod
    def _landmark_distance(first, second) -> float:
        """Measure the distance between two normalized hand landmarks."""
        return ((first.x - second.x) ** 2 + (first.y - second.y) ** 2) ** 0.5

    @classmethod
    def _is_finger_heart(cls, landmarks) -> bool:
        """Detect a thumb-index pinch relative to palm size, with other fingers curled."""
        pinch_distance = cls._landmark_distance(landmarks[4], landmarks[8])
        palm_size = cls._landmark_distance(landmarks[0], landmarks[9])
        maximum_pinch_distance = max(
            cls.MINIMUM_FINGER_HEART_TIP_DISTANCE,
            palm_size * cls.FINGER_HEART_PALM_RATIO,
        )
        middle_curled = not cls._finger_extended(landmarks, 12, 10, 9)
        ring_curled = not cls._finger_extended(landmarks, 16, 14, 13)
        pinky_curled = not cls._finger_extended(landmarks, 20, 18, 17)

        return (
            pinch_distance <= maximum_pinch_distance
            and middle_curled
            and ring_curled
            and pinky_curled
        )

    @staticmethod
    def _finger_extended(landmarks, tip: int, pip: int, mcp: int) -> bool:
        """Check whether the finger continues mostly straight past its PIP joint."""
        base = landmarks[mcp]
        joint = landmarks[pip]
        fingertip = landmarks[tip]
        base_vector = (joint.x - base.x, joint.y - base.y)
        tip_vector = (fingertip.x - joint.x, fingertip.y - joint.y)
        base_length = (base_vector[0] ** 2 + base_vector[1] ** 2) ** 0.5
        tip_length = (tip_vector[0] ** 2 + tip_vector[1] ** 2) ** 0.5

        if base_length <= 1e-6 or tip_length < base_length * 0.4:
            return False

        alignment = (
            base_vector[0] * tip_vector[0] + base_vector[1] * tip_vector[1]
        ) / (base_length * tip_length)
        return alignment >= 0.35

    @staticmethod
    def _thumb_extended(landmarks) -> bool:
        """Estimate thumb extension by comparing its tip and joint distances."""
        tip = landmarks[4]
        joint = landmarks[3]
        index_base = landmarks[5]
        tip_distance = ((tip.x - index_base.x) ** 2 + (tip.y - index_base.y) ** 2) ** 0.5
        joint_distance = (
            (joint.x - index_base.x) ** 2 + (joint.y - index_base.y) ** 2
        ) ** 0.5
        return tip_distance > joint_distance * 1.15

    def _classify_hand(self, landmarks) -> Optional[str]:
        """Map landmark positions to one of the supported hand gestures."""
        index = self._finger_extended(landmarks, 8, 6, 5)
        middle = self._finger_extended(landmarks, 12, 10, 9)
        ring = self._finger_extended(landmarks, 16, 14, 13)
        pinky = self._finger_extended(landmarks, 20, 18, 17)
        fingers = (index, middle, ring, pinky)
        thumb = self._thumb_extended(landmarks)

        if self._is_finger_heart(landmarks):
            return "finger_heart"
        if thumb and landmarks[4].y < landmarks[3].y and not any(fingers):
            return "thumbs_up"
        if index and middle and not ring and not pinky:
            return "peace_sign"
        if all(fingers):
            return "open_palm"
        if index and not middle and not ring and not pinky:
            return "pointing_finger"
        if not any(fingers):
            return "fist"
        return None

    def close(self) -> None:
        """Release the Hands model's resources."""
        self._detector.close()
