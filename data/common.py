"""데이터 파이프라인 공용 경로·도구."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AITRACE_DATA", REPO.parent / "ai-trace-data"))
RAW = DATA / "raw"
SOURCES_DIR = DATA / "sources"
SOURCES_JSONL = DATA / "sources.jsonl"
MANIFEST = DATA / "manifest.jsonl"
SPLITS = DATA / "splits"
LOGS = DATA / "logs"

FPS = 8
WIDTH, HEIGHT = 320, 180
CRF_SOURCE = 18
MAX_SOURCE_S = 20.0


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffprobe_exe() -> str | None:
    return shutil.which("ffprobe")


def probe(path: Path) -> dict:
    """fps, width, height, duration_s. ffprobe가 없으면 PyAV."""
    exe = ffprobe_exe()
    if exe:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:format=duration",
             "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
        j = json.loads(out)
        st = j["streams"][0]
        rate = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
        if rate in ("0/0", "0/1"):
            rate = st.get("r_frame_rate", "0/1")
        n, d = (float(x) for x in rate.split("/"))
        return {"fps": round(n / d, 3) if d else 0.0, "width": int(st["width"]), "height": int(st["height"]),
                "duration_s": float(j.get("format", {}).get("duration") or 0.0)}
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return {"fps": float(s.average_rate or 0), "width": s.width, "height": s.height,
                "duration_s": float(c.duration or 0) / 1e6}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
