"""Start the MemeCam webcam application."""

import logging

from core.meme_cam import MemeCam


def main() -> None:
    """Configure logging and run MemeCam."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    app = MemeCam()
    app.run()


if __name__ == "__main__":
    main()
