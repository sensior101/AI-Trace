"""실제 모델이 준비되기 전 웹 개발용 예측기. ml.infer.predict와 시그니처·출력 계약이 같다.

점수는 영상 길이에 맞춰 fixtures 패턴을 반복해 만든다(의미 없는 값). 근거 이미지는 실제 영상 프레임을 쓰고,
히트맵은 가짜 원형 그라데이션이다. model_version에 "stub"을 넣어 실제 결과와 헷갈리지 않게 한다.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from backend.config import REPO

FIXTURE = json.loads((REPO / "fixtures" / "analysis_result_sample.json").read_text(encoding="utf-8"))
PATTERN = [s["raw_score"] for s in FIXTURE["segments"]]  # None 포함(디코딩 실패 흉내)


def _level(score):
    if score is None:
        return "unknown"
    return "high" if score >= 80 else "elevated" if score >= 60 else "uncertain" if score >= 30 else "low"


def _frames_at(video_path: Path, times: list[float]) -> dict[float, np.ndarray]:
    import av
    out: dict[float, np.ndarray] = {}
    with av.open(str(video_path)) as c:
        want = sorted(times)
        for f in c.decode(video=0):
            if f.pts is None:
                continue
            t = float(f.pts * f.time_base)
            while want and t + 1e-3 >= want[0]:
                out[want.pop(0)] = f.to_ndarray(format="rgb24")
            if not want:
                break
    return out


def _save_png(arr: np.ndarray, path: Path):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _fake_heatmap(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cy, cx = rng.uniform(0.3, 0.7) * h, rng.uniform(0.3, 0.7) * w
    yy, xx = np.mgrid[0:h, 0:w]
    v = np.exp(-(((yy - cy) / (0.25 * h)) ** 2 + ((xx - cx) / (0.25 * w)) ** 2))
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = (80 * (1 - v)).astype(np.uint8)
    rgba[..., 3] = (200 * v).astype(np.uint8)
    return rgba


def predict(video_path: str | Path, out_dir: str | Path,
            progress: Callable[[str, int], None] | None = None) -> dict:
    import av
    video_path, out_dir = Path(video_path), Path(out_dir)
    progress = progress or (lambda s, p: None)
    progress("decoding", 10)
    with av.open(str(video_path)) as c:
        duration = float(c.duration) / 1e6 if c.duration else 0.0
    if duration <= 0:
        raise ValueError("UNDECODABLE: 길이를 알 수 없음")
    time.sleep(0.2)
    progress("inference", 40)
    n = max(1, math.ceil(duration - 1e-6))
    segs = []
    for i in range(n):
        raw = PATTERN[i % len(PATTERN)]
        start, end = float(i), float(min(i + 1, duration))
        score = None if raw is None else int(raw + 0.5)
        segs.append({"id": f"s{i}", "start_s": round(start, 3), "end_s": round(end, 3), "score": score,
                     "raw_score": raw, "level": _level(score), "evidence_status": "not_computed"})
    segs[-1]["end_s"] = round(duration, 3)
    if segs[-1]["end_s"] <= segs[-1]["start_s"]:  # 마지막 조각이 너무 짧으면 앞 구간에 붙인다
        segs.pop()
        segs[-1]["end_s"] = round(duration, 3)
    time.sleep(0.2)

    progress("explaining", 70)
    ev_dir = out_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    targets = [s for s in segs if s["score"] is not None and s["score"] >= 60]
    times = [s["start_s"] + 0.25 for s in targets] + [s["start_s"] + 0.75 for s in targets]
    frames = _frames_at(video_path, [t for t in times if t < duration])
    for k, s in enumerate(targets):
        if k % 5 == 4:  # 근거 실패 흉내
            s["evidence_status"] = "unavailable"
            (ev_dir / f"{s['id']}.json").write_text(json.dumps({
                "segment_id": s["id"], "evidence_status": "unavailable", "method": "frame_mask", "frames": [],
                "summary": "근거 계산 중 오류가 발생해 근거를 제공할 수 없습니다. 점수는 유효합니다.", "limitations": []},
                ensure_ascii=False), encoding="utf-8")
            continue
        items = []
        for j, off in enumerate((0.25, 0.75)):
            t = s["start_s"] + off
            if t not in frames:
                continue
            tag = f"{s['id']}_{int(round(t * 100)):05d}"
            _save_png(frames[t], out_dir / "assets" / f"frame_{tag}.png")
            heat = None
            if j == 0:
                h, w, _ = frames[t].shape
                _save_png(_fake_heatmap(h, w, k), out_dir / "assets" / f"heat_{tag}.png")
                heat = f"heat_{tag}"
            items.append({"time_s": round(t, 3), "delta_score": round(18.4 / (j + 1), 1),
                          "image_asset_id": f"frame_{tag}", "heatmap_asset_id": heat})
        s["evidence_status"] = "ready"
        (ev_dir / f"{s['id']}.json").write_text(json.dumps({
            "segment_id": s["id"], "evidence_status": "ready", "method": "frame_mask+patch_occlusion", "frames": items,
            "summary": f"[스텁] {items[0]['time_s']}초 프레임을 빼고 다시 계산하면 점수가 {items[0]['delta_score']}점 낮아집니다."
            if items else "[스텁] 근거 프레임 없음",
            "limitations": ["스텁 예측기의 가짜 근거입니다.", "기여 영역은 생성 여부의 확정 증거가 아닙니다."]},
            ensure_ascii=False), encoding="utf-8")
    progress("saving", 90)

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
        "model_version": "stub", "duration_s": round(duration, 3), "sample_fps": 4, "threshold": 80,
        "temperature": 1.0, "video_url": None, "segments": segs, "high_ranges": high,
        "warnings": [f"{s['start_s']:.1f}–{s['end_s']:.1f}초 구간은 분석하지 못했습니다(스텁)." for s in nulls]
        + ["스텁 예측기 결과입니다. 점수는 의미가 없습니다."],
    }
