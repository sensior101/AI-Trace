"""manifest 한 줄(혼합 레시피)로 영상을 만들고, 시각별 정답 레이블을 돌려준다. (계약: contracts/README.md 1절)

정규화된 원본은 모두 8fps이므로 조각 경계는 프레임 단위(1/8초)로 정확히 자른다.
같은 entry·crf면 같은 결과가 나오도록 x264 설정을 고정한다.
"""
from __future__ import annotations

import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from data.common import CRF_SOURCE, DATA, FPS, SOURCES_JSONL, ffmpeg_exe, read_jsonl


@lru_cache(maxsize=1)
def _source_paths() -> dict[str, Path]:
    return {r["source_id"]: DATA / r["path"] for r in read_jsonl(SOURCES_JSONL)}


def _frames(seconds: float) -> int:
    return int(round(seconds * FPS))


def render_mix(entry: dict, crf: int | None, out_path: str | Path, *,
               source_paths: dict[str, Path] | None = None) -> Path:
    """manifest 한 줄로 영상을 만든다. crf=None이면 원본과 같은 CRF 18로 연결만 한다(추가 열화 없음)."""
    paths = source_paths or _source_paths()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pieces = sorted(entry["sources"], key=lambda p: p["start_s"])

    inputs: list[str] = []
    filters: list[str] = []
    for i, p in enumerate(pieces):
        inputs += ["-i", str(paths[p["id"]])]
        a = _frames(p["src_start_s"])
        n = _frames(p["end_s"]) - _frames(p["start_s"])
        filters.append(f"[{i}:v]trim=start_frame={a}:end_frame={a + n},setpts=PTS-STARTPTS,fps={FPS}[v{i}]")
    concat_in = "".join(f"[v{i}]" for i in range(len(pieces)))
    filters.append(f"{concat_in}concat=n={len(pieces)}:v=1:a=0[out]")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(";\n".join(filters))
        script = f.name
    try:
        # ffmpeg 7+ 의 "-/옵션 파일" 문법 (9에서 -filter_complex_script 제거됨)
        cmd = [ffmpeg_exe(), "-y", "-v", "error", *inputs, "-/filter_complex", script, "-map", "[out]",
               "-frames:v", str(_frames(entry["duration_s"])), "-an", "-c:v", "libx264", "-preset", "medium",
               "-crf", str(CRF_SOURCE if crf is None else crf), "-pix_fmt", "yuv420p", "-g", str(FPS * 2),
               "-threads", "1", "-r", str(FPS), str(out_path)]
        subprocess.run(cmd, check=True, capture_output=True)
    finally:
        Path(script).unlink(missing_ok=True)
    return out_path


def frame_labels(entry: dict, times_s: Sequence[float]) -> np.ndarray:
    """각 시각의 source label (0 실제, 1 AI). 반개구간 [start_s, end_s). 영상 밖 시각은 -1."""
    pieces = sorted(entry["sources"], key=lambda p: p["start_s"])
    starts = np.array([p["start_s"] for p in pieces])
    ends = np.array([p["end_s"] for p in pieces])
    labels = np.array([p["label"] for p in pieces], dtype=np.int8)
    t = np.asarray(times_s, dtype=float)
    idx = np.searchsorted(starts, t, side="right") - 1
    out = np.full(t.shape, -1, dtype=np.int8)
    ok = (idx >= 0) & (t < ends[np.clip(idx, 0, len(ends) - 1)])
    out[ok] = labels[idx[ok]]
    return out
