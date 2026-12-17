"""Settings for the MemeCam application."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Application settings with beginner-friendly defaults."""

    camera_index: int = 0
    camera_width: int = 960
    camera_height: int = 720
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5
    smoothing_window: int = 7
    smoothing_votes: int = 4
    window_name: str = "MemeCam - press Q or Esc to quit"
    meme_directory: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "memes"
    )

    def __post_init__(self) -> None:
        """Reject settings that would make the application unusable."""
        if self.camera_index < 0:
            raise ValueError("camera_index must be zero or a positive number.")
        if self.camera_width <= 0 or self.camera_height <= 0:
            raise ValueError("Camera width and height must be positive.")
        if not 0.0 <= self.detection_confidence <= 1.0:
            raise ValueError("detection_confidence must be between 0 and 1.")
        if not 0.0 <= self.tracking_confidence <= 1.0:
            raise ValueError("tracking_confidence must be between 0 and 1.")
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")
        if not 1 <= self.smoothing_votes <= self.smoothing_window:
            raise ValueError(
                "smoothing_votes must be between 1 and smoothing_window."
            )
