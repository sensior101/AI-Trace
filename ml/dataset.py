"""특징 캐시 + manifest → 학습/평가용 배열.

한 split·CRF의 모든 영상 창을 한 번에 메모리에 올린다(train 약 25k 창 × 8 × 768 fp16 ≈ 0.3GB/CRF).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data.common import MANIFEST, read_jsonl
from ml.cache_features import cache_path
from ml.windows import WIN, build_windows, true_intervals


@dataclass
class SplitData:
    split: str
    crf: int
    x: np.ndarray          # [N, WIN, 768] float16
    mask: np.ndarray       # [N, WIN] bool
    in_seg: np.ndarray     # [N, WIN] bool
    target: np.ndarray     # [N] float32
    frame_y: np.ndarray    # [N, WIN] int8
    video_slices: dict = field(default_factory=dict)   # video_id → (start, end) 행 범위
    videos: list = field(default_factory=list)         # [{video_id, bounds, true, control, entry}]
    missing: list = field(default_factory=list)


def load_split(split: str, crf: int, video_ids: set[str] | None = None, feat_dir=None) -> SplitData:
    """feat_dir: 특징 폴더(기본 = 고정 CLIP 캐시). LoRA 모델은 자기 특징 폴더를 넘긴다."""
    rows = [r for r in read_jsonl(MANIFEST) if r["split"] == split and (video_ids is None or r["video_id"] in video_ids)]
    xs, ms, ins, ts, fys, vids, slices, missing = [], [], [], [], [], [], {}, []
    n = 0
    for r in rows:
        p = cache_path(r["video_id"], crf, feat_dir)
        if not p.exists():
            missing.append(r["video_id"])
            continue
        z = np.load(p)
        w = build_windows(r["video_id"], r["duration_s"], z["times"], z["valid"], r)
        feats = z["feats"]
        xs.append(feats[w.idx])  # [S, WIN, D]
        ms.append(w.mask)
        ins.append(w.in_seg)
        ts.append(w.target)
        fys.append(w.frame_y)
        s = len(w.target)
        slices[r["video_id"]] = (n, n + s)
        n += s
        vids.append({"video_id": r["video_id"], "bounds": w.bounds, "true": true_intervals(r),
                     "control": r["control"], "entry": r})
    if not xs:
        empty = np.zeros((0, WIN), bool)
        return SplitData(split, crf, np.zeros((0, WIN, 768), np.float16), empty, empty, np.zeros(0, np.float32),
                         np.zeros((0, WIN), np.int8), {}, [], missing)
    return SplitData(split, crf, np.concatenate(xs), np.concatenate(ms), np.concatenate(ins), np.concatenate(ts),
                     np.concatenate(fys), slices, vids, missing)
