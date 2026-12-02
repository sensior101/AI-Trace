"""평가 지표. 정의는 기획서 12장.

- Segment F1 / AUROC: 1초 구간 단위. 정답 = 구간 안 AI 프레임 비율 ≥ 0.5.
- Temporal IoU: 영상마다 (예측 AI 구간 합집합 ∩ 정답 AI 구간 합집합) 길이 / 합집합 길이.
  둘 다 비어 있으면(실제만 있는 영상을 정확히 맞힘) 1.0으로 둔다 — 이 경우 수를 따로 센다.
- 경계 MAE: 예측 구간(이어진 양성 구간 병합)과 정답 구간을 IoU 큰 순서로 1:1 매칭, 시작·끝 절대오차 평균.
  매칭 안 된 예측·정답 구간 수를 함께 보고한다. 출력이 1초 단위라 약 0.5초가 해상도 한계다.
- ECE: 10구간 신뢰도 보정 오차(구간 확률 vs 이진 정답).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

Interval = tuple[float, float]


def binary_labels(ratio: np.ndarray) -> np.ndarray:
    return (np.asarray(ratio) >= 0.5).astype(int)


def f1_score(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """순위 기반 AUROC(동점은 평균 순위). 한 클래스만 있으면 nan."""
    y, s = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    prob, y = np.asarray(prob, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() / len(prob) * abs(prob[m].mean() - y[m].mean())
    return float(total)


def merge_positive(bounds: Sequence[Interval], positive: Sequence[bool]) -> list[Interval]:
    out: list[list[float]] = []
    for (a, b), p in zip(bounds, positive):
        if not p:
            continue
        if out and abs(out[-1][1] - a) < 1e-6:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _length(iv: Sequence[Interval]) -> float:
    return float(sum(b - a for a, b in iv))


def _intersection(a: Sequence[Interval], b: Sequence[Interval]) -> float:
    tot = 0.0
    for a0, a1 in a:
        for b0, b1 in b:
            tot += max(0.0, min(a1, b1) - max(a0, b0))
    return tot


def temporal_iou(pred: Sequence[Interval], true: Sequence[Interval]) -> float:
    inter = _intersection(pred, true)
    union = _length(pred) + _length(true) - inter
    return 1.0 if union <= 1e-9 else inter / union


def boundary_errors(pred: Sequence[Interval], true: Sequence[Interval]) -> dict:
    """IoU가 큰 쌍부터 1:1 매칭. 반환: 매칭된 시작·끝 오차 목록과 미매칭 수."""
    pairs = []
    for i, p in enumerate(pred):
        for j, t in enumerate(true):
            inter = max(0.0, min(p[1], t[1]) - max(p[0], t[0]))
            if inter > 0:
                pairs.append((inter / (p[1] - p[0] + t[1] - t[0] - inter), i, j))
    pairs.sort(reverse=True)
    used_p, used_t, errs = set(), set(), []
    for _, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        errs += [abs(pred[i][0] - true[j][0]), abs(pred[i][1] - true[j][1])]
    return {"errors": errs, "unmatched_pred": len(pred) - len(used_p), "unmatched_true": len(true) - len(used_t)}


def evaluate(videos: list[dict], threshold: float) -> dict:
    """videos: [{"ratio": [S], "prob": [S](0~1), "bounds": [(a,b)]*S, "true": [(a,b)...], "control": str|None}]"""
    ratio = np.concatenate([v["ratio"] for v in videos])
    prob = np.concatenate([v["prob"] for v in videos])
    ok = ~np.isnan(ratio) & ~np.isnan(prob)
    y = binary_labels(ratio[ok])
    seg = f1_score(y, prob[ok] >= threshold)
    ious, errs, um_p, um_t, both_empty = [], [], 0, 0, 0
    per_video_f1 = []
    for v in videos:
        good = ~np.isnan(v["prob"])
        pred_iv = merge_positive([b for b, g in zip(v["bounds"], good) if g], v["prob"][good] >= threshold)
        ious.append(temporal_iou(pred_iv, v["true"]))
        both_empty += int(not pred_iv and not v["true"])
        be = boundary_errors(pred_iv, v["true"])
        errs += be["errors"]
        um_p += be["unmatched_pred"]
        um_t += be["unmatched_true"]
        vr = v["ratio"][good & ~np.isnan(v["ratio"])]
        if len(vr):
            per_video_f1.append(f1_score(binary_labels(vr), v["prob"][good & ~np.isnan(v["ratio"])] >= threshold)["f1"])
    return {
        "threshold": threshold, "n_segments": int(ok.sum()), "n_videos": len(videos),
        "segment_f1": seg["f1"], "segment_precision": seg["precision"], "segment_recall": seg["recall"],
        "segment_auroc": auroc(y, prob[ok]), "ece": ece(prob[ok], y),
        "video_mean_f1": float(np.mean(per_video_f1)) if per_video_f1 else float("nan"),
        "temporal_iou": float(np.mean(ious)), "tiou_both_empty_videos": both_empty,
        "boundary_mae_s": float(np.mean(errs)) if errs else float("nan"),
        "unmatched_pred": um_p, "unmatched_true": um_t,
    }
