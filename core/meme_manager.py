"""Load and display user-provided meme images."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from core.action_recognizer import ALL_ACTIONS


LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MemeManager:
    """Find local meme images and fit them into the application's display."""

    def __init__(self, meme_directory: Path) -> None:
        """Load valid images from one subfolder per action."""
        self.meme_directory = Path(meme_directory)
        self._images: Dict[str, List[np.ndarray]] = {
            action: [] for action in ALL_ACTIONS
        }
        self._load_images()

    def _load_images(self) -> None:
        """Read supported image files and warn about unusable paths."""
        if not self.meme_directory.is_dir():
            LOGGER.warning(
                "Meme folder was not found: %s. Create it and add action folders.",
                self.meme_directory,
            )
            return

        for action in sorted(ALL_ACTIONS):
            action_folder = self.meme_directory / action
            if not action_folder.is_dir():
                continue
            for image_path in sorted(action_folder.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    LOGGER.warning("Could not read meme image: %s", image_path)
                    continue
                self._images[action].append(image)

    def get_meme(self, action: str) -> Optional[np.ndarray]:
        """Return the first loaded image for an action, or None if there is none."""
        images = self._images.get(action, [])
        return images[0] if images else None

    def render_panel(
        self, action: str, panel_height: int, panel_width: int
    ) -> np.ndarray:
        """Create a labeled panel containing the action's image or a helpful hint."""
        if panel_height <= 0 or panel_width <= 0:
            raise ValueError("Panel dimensions must be positive.")

        panel = np.full((panel_height, panel_width, 3), 30, dtype=np.uint8)
        title = f"Action: {action.replace('_', ' ').title()}"
        cv2.putText(
            panel,
            title,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        image = self.get_meme(action)
        if image is None:
            message = f"Add an image to memes/{action}/"
            cv2.putText(
                panel,
                message,
                (12, min(70, panel_height - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (190, 210, 230),
                1,
                cv2.LINE_AA,
            )
            return panel

        available_height = max(1, panel_height - 48)
        available_width = max(1, panel_width - 24)
        image_height, image_width = image.shape[:2]
        scale = min(
            available_width / image_width,
            available_height / image_height,
        )
        resized_width = max(1, int(image_width * scale))
        resized_height = max(1, int(image_height * scale))
        resized = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_AREA
        )
        x_offset = (panel_width - resized_width) // 2
        y_offset = 42 + (available_height - resized_height) // 2
        panel[
            y_offset : y_offset + resized_height,
            x_offset : x_offset + resized_width,
        ] = resized
        return panel
