"""웹 데모용 추론. 계약: contracts/README.md 2절의 predict().

사용 모델: 환경변수 AITRACE_MODEL(예: "B4_seed0"). 없으면 B4 → B3p → B1 → B0 순서로 있는 체크포인트를 쓴다.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from data.common import DATA
from ml.explain import frame_mask_deltas, heatmap_rgba, patch_heatmap, score_fn
from ml.models import build
from ml.windows import OFFSETS, build_windows

CKPT_DIR = DATA / "checkpoints"
EVIDENCE_MIN_SCORE = 60      # 이 점수 이상 구간만 근거를 계산한다
PATCH_MIN_SCORE = 80         # 패치 히트맵은 빨간 구간만(계산량)
TOP_FRAMES = 2
LIMITATIONS = ["기여 영역은 생성 여부의 확정 증거가 아닙니다.",
               "점수는 이 모델이 학습한 생성기·영상 분포에서만 의미가 있습니다."]


def _level(score):
    if score is None:
        return "unknown"
    return "high" if score >= 80 else "elevated" if score >= 60 else "uncertain" if score >= 30 else "low"


@lru_cache(maxsize=1)
def load_model(name: str | None = None):
    name = name or os.environ.get("AITRACE_MODEL")
    cands = [name] if name else ["B4_seed0", "B3p_seed0", "B1_seed0", "B0_seed0"]
    for c in cands:
        p = CKPT_DIR / f"{c}.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = build(ck["model_name"])
            m.load_state_dict(ck["state_dict"])
            return m.eval(), float(ck["temperature"]), c
    raise FileNotFoundError(f"체크포인트 없음: {cands} in {CKPT_DIR}")


@lru_cache(maxsize=2)
def _encoder(device: str = "cuda"):
    from ml.features import FrameEncoder
    return FrameEncoder(device=device)


def _save_png(arr: np.ndarray, path: Path):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def predict(video_path: str | Path, out_dir: str | Path,
            progress: Callable[[str, int], None] | None = None) -> dict:
    import av
    from ml.preprocess import normalize_video, sample_frames, to_clip_tensor
    from tools.gpu_lock import try_gpu_lock

    progress = progress or (lambda s, p: None)
    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    progress("decoding", 5)
    try:
        with av.open(str(video_path)) as c:
            duration = float(c.duration) / 1e6 if c.duration else 0.0
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"UNDECODABLE: {e!r}")
    with tempfile.TemporaryDirectory() as td:
        norm = normalize_video(video_path, Path(td) / "norm.mp4")
        times, frames, valid = sample_frames(norm)
    if duration <= 0:
        duration = len(times) / 4
    progress("decoding", 25)

    model, T, model_id = load_model()
    # GPU를 다른 작업(학습·생성)이 쓰는 중이면 기다리지 않고 CPU로 돈다
    with try_gpu_lock("web:predict") as got_gpu:
        enc = _encoder("cuda" if got_gpu and torch.cuda.is_available() else "cpu")
        dev = enc.device
        max_patch = 999 if dev == "cuda" else 3  # CPU에서는 패치 히트맵을 상위 3구간만
        model = model.to(dev)
        progress("inference", 35)
        feats = torch.from_numpy(enc.encode(to_clip_tensor(frames)).astype(np.float32)).to(dev)
        w = build_windows("upload", duration, times, valid)
        x = feats[torch.from_numpy(w.idx).to(dev)]
        mask, in_seg = torch.from_numpy(w.mask).to(dev), torch.from_numpy(w.in_seg).to(dev)
        score = score_fn(model, T)
        with torch.no_grad():
            raw = score(x, mask, in_seg).cpu().numpy()
        progress("inference", 65)

        segs = []
        for k, (a, b) in enumerate(w.bounds):
            r = None if math.isnan(raw[k]) else round(float(raw[k]), 2)
            s = None if r is None else int(r + 0.5)
            segs.append({"id": f"s{k}", "start_s": round(a, 3), "end_s": round(b, 3), "score": s, "raw_score": r,
                         "level": _level(s), "evidence_status": "not_computed"})

        progress("explaining", 70)
        ev_dir = out_dir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        targets = [s for s in segs if s["score"] is not None and s["score"] >= EVIDENCE_MIN_SCORE]
        for n, s in enumerate(targets):
            k = int(s["id"][1:])
            try:
                base, deltas = frame_mask_deltas(score, x[k], mask[k], in_seg[k])
                order = [j for j in np.argsort(-np.nan_to_num(deltas, nan=-1e9)) if not np.isnan(deltas[j])][:TOP_FRAMES]
                items = []
                for rank, j in enumerate(order):
                    t = float(w.bounds[k][0] + OFFSETS[j])
                    row = int(w.idx[k, j])
                    tag = f"{s['id']}_{int(round(t * 100)):05d}"
                    _save_png(frames[row], out_dir / "assets" / f"frame_{tag}.png")
                    heat_id = None
                    if rank == 0 and s["score"] >= PATCH_MIN_SCORE and deltas[j] > 0 and max_patch > 0:
                        max_patch -= 1
                        hm = patch_heatmap(score, enc, frames[row], j, x[k], mask[k], in_seg[k])
                        h, wd, _ = frames[row].shape
                        _save_png(heatmap_rgba(hm, h, wd), out_dir / "assets" / f"heat_{tag}.png")
                        heat_id = f"heat_{tag}"
                    items.append({"time_s": round(t, 3), "delta_score": round(float(np.clip(deltas[j], -100, 100)), 1),
                                  "image_asset_id": f"frame_{tag}", "heatmap_asset_id": heat_id})
                top = items[0] if items else None
                if top is None:
                    summary = "이 구간은 유효한 프레임이 하나뿐이라 프레임별 기여도를 계산할 수 없습니다."
                elif top["delta_score"] > 0:
                    summary = (f"{top['time_s']:.2f}초 프레임을 빼고 다시 계산하면 점수가 {top['delta_score']:.1f}점 낮아집니다."
                               + (" 히트맵은 그 프레임에서 가렸을 때 점수가 가장 많이 떨어진 영역입니다." if top["heatmap_asset_id"] else ""))
                else:
                    summary = "어느 프레임 하나를 빼도 점수가 낮아지지 않습니다. 점수가 창 전체에 고르게 의존합니다."
                ev = {"segment_id": s["id"], "evidence_status": "ready",
                      "method": "frame_mask+patch_occlusion" if any(i["heatmap_asset_id"] for i in items) else "frame_mask",
                      "frames": items, "summary": summary, "limitations": LIMITATIONS}
                s["evidence_status"] = "ready"
            except Exception as e:  # noqa: BLE001 - 근거 실패는 점수를 지우지 않는다
                ev = {"segment_id": s["id"], "evidence_status": "unavailable", "method": "frame_mask", "frames": [],
                      "summary": f"근거 계산 중 오류가 발생해 근거를 제공할 수 없습니다. 점수는 유효합니다. ({type(e).__name__})",
                      "limitations": []}
                s["evidence_status"] = "unavailable"
            (ev_dir / f"{s['id']}.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
            progress("explaining", 70 + int(20 * (n + 1) / max(1, len(targets))))

    progress("saving", 95)
    high, cur = [], None
    for s in segs:
        if s["score"] is not None and s["score"] >= 80:
            if cur and abs(cur["end_s"] - s["start_s"]) < 1e-6:
                cur["end_s"] = s["end_s"]
            else:
                cur = {"start_s": s["start_s"], "end_s": s["end_s"]}
                high.append(cur)
        else:
            cur = None
    nulls = [s for s in segs if s["score"] is None]
    return {
        "schema_version": "1.0", "job_id": None, "status": "partial" if nulls else "completed",
        "model_version": model_id, "duration_s": round(duration, 3), "sample_fps": 4, "threshold": 80,
        "temperature": round(T, 4), "video_url": None, "segments": segs, "high_ranges": high,
        "warnings": [f"{s['start_s']:.1f}–{s['end_s']:.1f}초 구간은 프레임을 읽지 못해 점수가 없습니다." for s in nulls],
    }
