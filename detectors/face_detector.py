"""Facial-action detection using MediaPipe Face Mesh landmarks."""

from typing import Optional

import cv2
import mediapipe as mp

from config import Config
from detectors.mediapipe_compat import check_mediapipe_compatibility


class FaceDetector:
    """Detect simple, visible facial actions without identifying a person."""

    MOUTH_OPEN_RATIO = 0.08
    EYE_CLOSED_RATIO = 0.16
    EYEBROW_RAISED_RATIO = 0.075

    def __init__(self, config: Config) -> None:
        """Create the Face Mesh model with the configured confidence values."""
        check_mediapipe_compatibility(mp)
        self._detector = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=config.detection_confidence,
            min_tracking_confidence=config.tracking_confidence,
        )

    def detect(self, frame) -> Optional[str]:
        """Return a facial action, or None when a face is not visible."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb_frame)
        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        if self._mouth_open_ratio(landmarks) >= self.MOUTH_OPEN_RATIO:
            return "mouth_open"
        if self._eyes_closed(landmarks):
            return "eyes_closed"
        if self._eyebrows_raised(landmarks):
            return "eyebrows_raised"
        return "neutral"

    @staticmethod
    def _distance(first, second) -> float:
        """Measure distance between two normalized face landmarks."""
        return ((first.x - second.x) ** 2 + (first.y - second.y) ** 2) ** 0.5

    def _mouth_open_ratio(self, landmarks) -> float:
        """Compare the mouth opening to the width of the mouth."""
        mouth_height = self._distance(landmarks[13], landmarks[14])
        mouth_width = self._distance(landmarks[61], landmarks[291])
        return mouth_height / max(mouth_width, 1e-6)

    def _eyes_closed(self, landmarks) -> bool:
        """Check whether both eye openings are small relative to eye width."""
        left_ratio = self._eye_ratio(
            landmarks[33],
            landmarks[133],
            landmarks[159],
            landmarks[145],
            landmarks[158],
            landmarks[153],
        )
        right_ratio = self._eye_ratio(
            landmarks[362],
            landmarks[263],
            landmarks[386],
            landmarks[374],
            landmarks[385],
            landmarks[380],
        )
        return (
            left_ratio < self.EYE_CLOSED_RATIO
            and right_ratio < self.EYE_CLOSED_RATIO
        )

    def _eye_ratio(
        self, outer, inner, upper_one, lower_one, upper_two, lower_two
    ) -> float:
        """Calculate an eye-aspect ratio from six eye landmarks."""
        width = self._distance(outer, inner)
        opening = self._distance(upper_one, lower_one) + self._distance(
            upper_two, lower_two
        )
        return opening / max(2.0 * width, 1e-6)

    def _eyebrows_raised(self, landmarks) -> bool:
        """Estimate raised brows from the brow-to-eye gap and face height."""
        face_height = self._distance(landmarks[10], landmarks[152])
        if face_height <= 1e-6:
            return False

        left_gap = abs(landmarks[105].y - landmarks[159].y) / face_height
        right_gap = abs(landmarks[334].y - landmarks[386].y) / face_height
        return (
            left_gap >= self.EYEBROW_RAISED_RATIO
            and right_gap >= self.EYEBROW_RAISED_RATIO
        )

    def close(self) -> None:
        """Release the Face Mesh model's resources."""
        self._detector.close()
