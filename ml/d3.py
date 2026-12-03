"""D3 (ICCV 2025, Zheng et al., arXiv:2508.00701, github.com/Zig-HS/D3) 재구현: 학습 없는 AI 영상 판별.

프레임마다 XCLIP-B/16 시각 특징을 뽑고, 연속 프레임 특징 거리(1차)의 변화(2차)를 구한 뒤
2차 특징의 표준편차를 점수로 쓴다. 실제 영상은 움직임이 불규칙해 표준편차가 크고,
생성 영상은 매끈해서 작다. 따라서 AI 점수 = -표준편차.

창: 8fps로 뽑은 2초(16프레임). 1초마다 창 하나 → 기존 1초 구간 점수와 같은 단위.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

FPS = 8
WIN = 16  # 2초


@lru_cache(maxsize=1)
def _xclip(device: str = "cpu"):
    from transformers import XCLIPModel
    m = XCLIPModel.from_pretrained("microsoft/xclip-base-patch16").eval().to(device)
    return m


MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def read_8fps(path: str | Path, crop: tuple[int, int, int, int] | None = None):
    """원본을 8fps로 뽑는다(가장 가까운 프레임). 긴 변 10%를 잘라 내고 224로 줄인다(D3 전처리)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, times, i, nxt = [], [], 0, 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if t + 1e-6 < nxt:
            continue
        nxt += 1.0 / FPS
        if crop:
            y0, y1, x0, x1 = crop
            f = f[y0:y1, x0:x1]
        h, w = f.shape[:2]
        if w >= h:
            c = int(w * 0.05)
            f = f[:, c:w - c]
        else:
            c = int(h * 0.05)
            f = f[c:h - c]
        f = cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        times.append(t)
    cap.release()
    return np.stack(out) if out else np.zeros((0, 224, 224, 3), np.uint8), np.array(times)


@torch.no_grad()
def frame_features(frames: np.ndarray, device: str = "cpu", bs: int = 32) -> np.ndarray:
    m = _xclip(device)
    x = (frames.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    n = len(x)
    if n % 8:  # XCLIP 시각 인코더는 8프레임 묶음 단위(프레임 간 메시지 토큰)라 마지막 프레임으로 채운다
        x = torch.cat([x, x[-1:].repeat(8 - n % 8, 1, 1, 1)])
    feats = []
    for k in range(0, len(x), bs):
        o = m.vision_model(pixel_values=x[k:k + bs].to(device))
        feats.append(m.visual_projection(o.pooler_output).float().cpu())
    return torch.cat(feats).numpy()[:n] if feats else np.zeros((0, 512), np.float32)


def d3_std(feats: np.ndarray) -> float:
    """창 하나의 D3 점수(2차 특징 표준편차). 프레임이 4개 미만이면 nan."""
    if len(feats) < 4:
        return float("nan")
    dt = 1.0 / FPS
    f1 = np.linalg.norm(np.diff(feats, axis=0), axis=1) / dt
    f2 = np.diff(f1) / dt
    return float(np.std(f2))


def window_scores(feats: np.ndarray, times: np.ndarray, duration: float) -> list[float]:
    """1초 구간마다, 구간 시작 0.5초 전부터 2초 창의 D3 표준편차."""
    n = max(1, int(np.ceil(duration - 1e-6)))
    out = []
    for k in range(n):
        a = k - 0.5
        sel = (times >= a) & (times < a + 2.0)
        out.append(d3_std(feats[sel]))
    return out
