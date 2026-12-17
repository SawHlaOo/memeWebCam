"""Compatibility checks for the MediaPipe API used by this project."""

import re
from types import ModuleType


MINIMUM_VERSION = (0, 10, 14)
EXCLUSIVE_MAXIMUM_VERSION = (0, 11, 0)


def check_mediapipe_compatibility(mediapipe: ModuleType) -> None:
    """Require a supported MediaPipe version with the legacy Solutions API."""
    version = getattr(mediapipe, "__version__", "")
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        raise RuntimeError(
            "Could not read the MediaPipe version. Install mediapipe==0.10.21."
        )

    parsed_version = tuple(int(part) for part in match.groups())
    if not MINIMUM_VERSION <= parsed_version < EXCLUSIVE_MAXIMUM_VERSION:
        raise RuntimeError(
            f"MediaPipe {version} is not supported. Install mediapipe==0.10.21 "
            "(supported API range: >=0.10.14,<0.11)."
        )

    solutions = getattr(mediapipe, "solutions", None)
    if (
        solutions is None
        or not hasattr(solutions, "hands")
        or not hasattr(solutions, "face_mesh")
    ):
        raise RuntimeError(
            "This MediaPipe installation does not include the legacy "
            "Solutions Hands and Face Mesh APIs. Install mediapipe==0.10.21."
        )
