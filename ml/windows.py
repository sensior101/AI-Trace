"""특징 캐시 → 1초 구간별 학습 샘플.

구간 k = [k, min(k+1, D)) (D = 영상 길이). 각 구간의 입력은 구간 중심 기준 2초 문맥 창:
  t = k-0.5, k-0.25, ..., k+1.25 (4fps × 8프레임). 영상 밖이거나 디코딩 실패한 프레임은 mask=False.
정답:
  - soft target = 구간 안 AI 프레임 비율 (8fps 원래 프레임 기준, frame_labels 사용)
  - frame_y = 창 안 각 샘플 시각의 label (B0 프레임 단위 학습용, 영상 밖은 -1)
  - in_seg = 창 안 프레임 중 구간 [k, k+1) 안에 있는 것 (B0의 "구간 안 프레임 평균"용)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from data.common import FPS
from data.render import frame_labels
from ml.preprocess import SAMPLE_FPS

WIN = 8  # 2초 × 4fps
OFFSETS = (np.arange(WIN) - 2) / SAMPLE_FPS  # 구간 시작 기준: -0.5 ... +1.25


def n_segments(duration_s: float) -> int:
    return max(1, math.ceil(duration_s - 1e-6))


def segment_bounds(duration_s: float) -> list[tuple[float, float]]:
    n = n_segments(duration_s)
    return [(float(k), float(min(k + 1, duration_s))) for k in range(n)]


@dataclass
class VideoWindows:
    video_id: str
    idx: np.ndarray      # [S, WIN] 특징 행 번호 (영상 밖은 0, mask로 가림)
    mask: np.ndarray     # [S, WIN] bool
    in_seg: np.ndarray   # [S, WIN] bool
    target: np.ndarray   # [S] float32 AI 비율 (정답이 없으면 nan)
    frame_y: np.ndarray  # [S, WIN] int8
    bounds: list[tuple[float, float]]


def build_windows(video_id: str, duration_s: float, times: np.ndarray, valid: np.ndarray,
                  entry: dict | None = None) -> VideoWindows:
    """times/valid: 캐시의 4fps 샘플 시각(0, 0.25, ...)과 유효 여부. entry가 있으면 정답도 만든다."""
    bounds = segment_bounds(duration_s)
    s = len(bounds)
    t = np.array([b[0] for b in bounds])[:, None] + OFFSETS[None, :]          # [S, WIN]
    row = np.rint(t * SAMPLE_FPS).astype(int)
    inside = (row >= 0) & (row < len(times)) & (t < duration_s - 1e-6)
    row_c = np.clip(row, 0, max(0, len(times) - 1))
    mask = inside & valid[row_c]
    starts = np.array([b[0] for b in bounds])[:, None]
    ends = np.array([b[1] for b in bounds])[:, None]
    in_seg = mask & (t >= starts - 1e-6) & (t < ends - 1e-6)
    if entry is None:
        target = np.full(s, np.nan, np.float32)
        frame_y = np.full((s, WIN), -1, np.int8)
    else:
        target = np.empty(s, np.float32)
        for k, (a, b) in enumerate(bounds):
            ft = np.arange(round(a * FPS), max(round(a * FPS) + 1, round(b * FPS))) / FPS  # 구간 안 원래 프레임 시각
            lab = frame_labels(entry, ft)
            lab = lab[lab >= 0]
            target[k] = lab.mean() if len(lab) else np.nan
        frame_y = frame_labels(entry, t.ravel()).reshape(s, WIN)
        frame_y[~mask] = -1
    return VideoWindows(video_id, np.where(mask, row_c, 0), mask, in_seg, target, frame_y, bounds)


def true_intervals(entry: dict) -> list[tuple[float, float]]:
    """정답 AI 구간(이어진 AI 조각은 합침)."""
    out: list[list[float]] = []
    for p in sorted(entry["sources"], key=lambda p: p["start_s"]):
        if p["label"] != 1:
            continue
        if out and abs(out[-1][1] - p["start_s"]) < 1e-6:
            out[-1][1] = p["end_s"]
        else:
            out.append([p["start_s"], p["end_s"]])
    return [(a, b) for a, b in out]
