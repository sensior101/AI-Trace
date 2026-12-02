from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AITRACE_DATA", REPO.parent / "ai-trace-data"))
JOBS_DIR = Path(os.environ.get("AITRACE_JOBS_DIR", DATA / "jobs"))
DB_PATH = Path(os.environ.get("AITRACE_DB", DATA / "jobs.db"))
PREDICTOR = os.environ.get("AITRACE_PREDICTOR", "stub")  # stub | real

MAX_BYTES = 100 * 1024 * 1024
MIN_DURATION_S = 2.0
MAX_DURATION_S = 120.0
ALLOWED_EXT = {".mp4": "mp4", ".mov": "mov", ".webm": "webm"}
ALLOWED_CONTAINERS = {"mp4", "mov", "webm", "matroska", "quicktime", "m4a", "3gp", "3g2", "mj2"}
