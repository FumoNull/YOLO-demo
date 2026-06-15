from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_ROOT = PROJECT_ROOT / ".cache"


def configure_runtime() -> None:
    paths = {
        "YOLO_CONFIG_DIR": CACHE_ROOT / "ultralytics",
        "MPLCONFIGDIR": CACHE_ROOT / "matplotlib",
        "TORCH_HOME": CACHE_ROOT / "torch",
        "HF_HOME": CACHE_ROOT / "huggingface",
    }

    for key, path in paths.items():
        os.environ.setdefault(key, str(path))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
