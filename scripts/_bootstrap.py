"""Put the repo root on sys.path so `python scripts/x.py` works without install.
(Prefer `pip install -e .`; this is a convenience fallback.)"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
