"""Thin WebRTC gateway around the existing digital-human pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

# On a checkout the `server` package lives in the Roadmap submodule. In the image
# that submodule is copied to the application root, so this is a no-op there.
_ROADMAP_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "Roadmap"
if _ROADMAP_ROOT.is_dir() and str(_ROADMAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROADMAP_ROOT))
