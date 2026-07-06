import sys
from pathlib import Path

POCS_DIR = Path(__file__).resolve().parent.parent / "pocs"

if str(POCS_DIR) not in sys.path:
    sys.path.insert(0, str(POCS_DIR))
