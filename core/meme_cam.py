"""Main webcam application and real-time display loop."""

import cv2
import numpy as np

from config import Config
from core.action_recognizer import ActionRecognizer
from core.meme_manager import MemeManager
from detectors.face_detector import FaceDetector
from detectors.hand_detector import HandDetector


class MemeCam:
    """Connect the webcam, detectors, stable action, and meme display."""

    def __init__(self, config: Config | None = None) -> None:
        """Create MemeCam and its detector and image-manager objects."""
        self.config = config or Config()
        self.face_detector = FaceDetector(self.config)
        self.hand_detector = HandDetector(self.config)
        self.action_recognizer = ActionRecognizer(
            self.config.smoothing_window,
            self.config.smoothing_votes,
        )
        self.meme_manager = MemeManager(self.config.meme_directory)
        self.last_face_action = None
        self.last_hand_action = None

    @staticmethod
    def _display_label(action: str | None, missing_label: str) -> str:
        """Turn an internal action name into a readable UI label."""
        if action is None:
            return missing_label
        return action.replace("_", " ").title()

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Detect actions in one frame and return the combined display image."""
        mirrored_frame = cv2.flip(frame, 1)
        self.last_face_action = self.face_detector.detect(mirrored_frame)
        self.last_hand_action = self.hand_detector.detect(mirrored_frame)
        action = self.action_recognizer.recognize(
            self.last_hand_action, self.last_face_action
        )

        cv2.putText(
            mirrored_frame,
            f"Face: {self._display_label(self.last_face_action, 'Not detected')}",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 240, 120),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            mirrored_frame,
            f"Hand: {self._display_label(self.last_hand_action, 'Not detected')}",
            (16, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 210, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            mirrored_frame,
            f"Stable action: {self._display_label(action, 'Neutral')}",
            (16, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            mirrored_frame,
            "Finger heart: pinch thumb + index; curl other 3",
            (16, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 220, 120),
            1,
            cv2.LINE_AA,
        )

        height, width = mirrored_frame.shape[:2]
        panel_width = max(260, width // 2)
        meme_panel = self.meme_manager.render_panel(action, height, panel_width)
        return np.hstack((mirrored_frame, meme_panel))

    def run(self) -> None:
        """Open the webcam, show frames, and stop on Q or Escape."""
        camera = cv2.VideoCapture(self.config.camera_index)
        if not camera.isOpened():
            camera.release()
            self.close()
            raise RuntimeError(
                f"Could not open webcam {self.config.camera_index}. "
                "Check the camera connection and camera_index in config.py."
            )

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
        try:
            while True:
                success, frame = camera.read()
                if not success or frame is None:
                    raise RuntimeError(
                        "The webcam stopped returning frames. Check that it is "
                        "connected and not in use by another application."
                    )

                display = self.process_frame(frame)
                cv2.imshow(self.config.window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            camera.release()
            self.close()
            cv2.destroyAllWindows()

    def close(self) -> None:
        """Release both MediaPipe models."""
        self.face_detector.close()
        self.hand_detector.close()
