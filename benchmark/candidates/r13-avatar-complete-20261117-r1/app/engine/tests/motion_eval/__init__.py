"""Offline evaluation of avatar motion naturalness.

The package is split so each layer can be tested without a GPU:

* ``package``  - the on-disk evaluation package (frames + labelled events)
* ``metrics``  - L0 (motion/continuity) and L1 (event alignment) metrics
* ``kpi``      - the acceptance thresholds and their pass/fail evaluation
* ``report``   - JSON/Markdown rendering and A/B comparison
* ``synthetic``- generated packages used by tests and judge sensitivity checks

Nothing here ships in the image: ``deploy/Dockerfile.dockerignore`` excludes
``engine/tests/``.
"""

from .package import Cue, EvalPackage, Frame, Turn, Window, load_package
from .metrics import evaluate
from .kpi import KPI, evaluate_kpis
from .report import render_markdown

__all__ = [
    "Cue",
    "EvalPackage",
    "Frame",
    "Turn",
    "Window",
    "load_package",
    "evaluate",
    "KPI",
    "evaluate_kpis",
    "render_markdown",
]
