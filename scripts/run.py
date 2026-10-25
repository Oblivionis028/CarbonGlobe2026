"""Entry point; no Kaggle upload or submission operation is implemented."""
from pathlib import Path
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carbonglobe.cli import main

if __name__ == "__main__":
    main()
