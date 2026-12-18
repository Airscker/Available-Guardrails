"""Repository locations shared by every study.

Downloaded data go to ``data/``, study outputs and model traces to ``results/``,
and generated figures and tables to ``figures/``, all at the repository root.
"""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
FIGURES = ROOT / "figures"
