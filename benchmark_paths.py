"""Resolve optional model assets for standalone and AITools checkouts."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LTX = Path(os.environ.get("LAYERRELAY_LTX_DIR",
                          HERE.parent.parent / "video-to-video" / "LTX-Video")).expanduser()
