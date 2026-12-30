import sys
from pathlib import Path

# Repo root goes LAST on sys.path: this repo has a top-level ``packaging/`` folder that would otherwise shadow pip's
# ``packaging`` module, which pytest itself imports.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.append(ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
