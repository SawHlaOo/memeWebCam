"""Combine detector results and smooth action changes over time."""

from collections import Counter, deque
from typing import Deque, Optional


HAND_ACTIONS = {
    "thumbs_up",
    "peace_sign",
    "open_palm",
    "fist",
    "pointing_finger",
    "heart_hands",
    "finger_heart",
}
FACE_ACTIONS = {"mouth_open", "eyes_closed", "eyebrows_raised", "neutral"}
ALL_ACTIONS = HAND_ACTIONS | FACE_ACTIONS


class ActionRecognizer:
    """Choose a single meme action and reduce frame-to-frame flicker."""

    def __init__(self, window_size: int = 7, minimum_votes: int = 4) -> None:
        """Create a rolling vote window for recent detector results."""
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if not 1 <= minimum_votes <= window_size:
            raise ValueError("minimum_votes must be between 1 and window_size.")
        self._history: Deque[str] = deque(maxlen=window_size)
        self._minimum_votes = minimum_votes
        self._current_action = "neutral"

    def recognize(
        self,
        hand_action: Optional[str],
        face_action: Optional[str],
    ) -> str:
        """Return the stable action, preferring a gesture over a face action."""
        if hand_action in HAND_ACTIONS:
            candidate = hand_action
        elif face_action in FACE_ACTIONS and face_action != "neutral":
            candidate = face_action
        else:
            candidate = "neutral"

        self._history.append(candidate)
        counts = Counter(self._history)
        winner, votes = counts.most_common(1)[0]
        if votes >= self._minimum_votes:
            self._current_action = winner
        return self._current_action
