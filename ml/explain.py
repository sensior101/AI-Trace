"""기여도 기반 근거 (기획서 11장).

프레임 마스킹: 구간의 2초 창에서 프레임 하나를 padding mask로 빼고 같은 모델로 다시 점수를 낸다.
  delta = 원래 점수 − 뺀 뒤 점수 (점수 단위 0~100). 양수면 그 프레임이 점수를 올리는 데 기여했다.
  (평균색 프레임으로 바꾸는 방식은 학습 때 보지 못한 입력을 만들어 쓰지 않는다.)
패치 가림: 기여가 가장 큰 프레임을 7×7 격자로 나눠 칸마다 회색으로 가리고 CLIP부터 다시 계산 → 칸별 delta 히트맵.
"""
from __future__ import annotations

import numpy as np
import torch

GRID = 7


def score_fn(model, T: float):
    """(x [B,W,D], mask, in_seg) → 점수 [B] (0~100, 보정 포함)."""
    def f(x, mask, in_seg):
        if model.kind == "frame":
            p = model.segment_prob(x, mask, in_seg).clamp(1e-6, 1 - 1e-6)
            z = torch.log(p / (1 - p))
        else:
            z = model.logits(x, mask, in_seg)
        return torch.sigmoid(z / T) * 100
    return f


@torch.no_grad()
def frame_mask_deltas(score, x: torch.Tensor, mask: torch.Tensor, in_seg: torch.Tensor) -> tuple[float, np.ndarray]:
    """x [W,D], mask/in_seg [W] → (원래 점수, 프레임별 delta [W], 가려진 프레임은 nan)."""
    base = float(score(x[None], mask[None], in_seg[None])[0])
    cand = torch.nonzero(mask).flatten().tolist()
    deltas = np.full(len(mask), np.nan)
    if len(cand) <= 1:
        return base, deltas
    xs = x[None].expand(len(cand), -1, -1)
    ms = mask[None].repeat(len(cand), 1)
    for i, j in enumerate(cand):
        ms[i, j] = False
    s = score(xs, ms, in_seg[None].expand(len(cand), -1)).cpu().numpy()
    deltas[cand] = base - s
    return base, deltas


@torch.no_grad()
def patch_heatmap(score, encoder, frame_rgb: np.ndarray, j: int, x: torch.Tensor, mask: torch.Tensor,
                  in_seg: torch.Tensor) -> np.ndarray:
    """frame_rgb [H,W,3] uint8 (창의 j번째 프레임) → 칸별 delta [GRID,GRID] (점수 단위)."""
    from ml.preprocess import CLIP_MEAN, to_clip_tensor

    h, w, _ = frame_rgb.shape
    gray = (CLIP_MEAN * 255).astype(np.uint8)
    imgs = []
    for gy in range(GRID):
        for gx in range(GRID):
            im = frame_rgb.copy()
            im[gy * h // GRID:(gy + 1) * h // GRID, gx * w // GRID:(gx + 1) * w // GRID] = gray
            imgs.append(im)
    feats = torch.from_numpy(encoder.encode(to_clip_tensor(np.stack(imgs)), batch_size=49).astype(np.float32))
    feats = feats.to(x.device)
    base = float(score(x[None], mask[None], in_seg[None])[0])
    xs = x[None].repeat(len(imgs), 1, 1)
    xs[:, j] = feats
    s = score(xs, mask[None].expand(len(imgs), -1), in_seg[None].expand(len(imgs), -1)).cpu().numpy()
    return (base - s).reshape(GRID, GRID)


def heatmap_rgba(delta: np.ndarray, h: int, w: int) -> np.ndarray:
    """양의 delta만 빨간 반투명으로. 최대 delta 기준 정규화(0 이하는 투명)."""
    pos = np.clip(delta, 0, None)
    v = pos / pos.max() if pos.max() > 1e-6 else pos
    big = np.kron(v, np.ones((int(np.ceil(h / GRID)), int(np.ceil(w / GRID)))))[:h, :w]
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = (90 * (1 - big)).astype(np.uint8)
    rgba[..., 3] = (210 * big).astype(np.uint8)
    return rgba
