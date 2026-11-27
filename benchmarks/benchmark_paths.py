"""Resolve optional model assets for standalone and AITools checkouts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING = ROOT / "models/t5-fox-embedding.pt"
LTX = Path(os.environ.get("LAYERRELAY_LTX_DIR",
                          ROOT.parent.parent / "video-to-video" / "LTX-Video")).expanduser()
