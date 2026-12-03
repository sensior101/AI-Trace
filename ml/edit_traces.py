"""편집 흔적: 원본 fps에서 복제 프레임(바로 앞 프레임과 사실상 같은 프레임)을 찾는다.

다른 프레임레이트 영상(예: 25fps AI 클립)을 30fps 편집본에 붙이면 편집기가 프레임을 반복해서 채운다.
정지 장면에서도 비슷한 프레임이 생길 수 있으므로, 앞뒤 프레임은 움직이는데 그 프레임만 멈춘 경우만 센다.
그런 프레임이 2초 이상 이어지고 영상의 나머지 구간보다 4배 이상 많을 때 편집 흔적으로 본다.
AI 생성의 직접 증거가 아니라 '이 구간이 다른 출처에서 왔을 가능성'의 근거다.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DUP_DIFF = 0.3      # 회색조 평균 절대차가 이 값보다 작으면 복제 프레임
MOVING_DIFF = 1.5   # 복제가 아닌 이웃 프레임 차이의 중앙값이 이 값 이상이어야 '움직이는 구간'


def frame_diffs(path: str | Path, width: int = 320):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prev, diffs = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        g = cv2.cvtColor(cv2.resize(f, (width, max(2, int(h * width / w))), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    return float(fps), np.array(diffs)


def repeated(diffs: np.ndarray, k: int = 3) -> np.ndarray:
    """복제 프레임: 바로 앞 프레임과 사실상 같은데, 앞뒤 k프레임은 실제로 움직이는 경우.
    정지 장면에서 우연히 비슷한 프레임은 이웃도 움직임이 작아서 빠진다."""
    dup = diffs < DUP_DIFF
    out = np.zeros_like(dup)
    for i in np.flatnonzero(dup):
        nb = np.concatenate([diffs[max(0, i - k):i], diffs[i + 1:i + 1 + k]])
        nb = nb[nb >= DUP_DIFF]
        out[i] = len(nb) >= 2 and np.median(nb) >= MOVING_DIFF
    return out


def per_second(fps: float, diffs: np.ndarray):
    """초마다 (복제 수, 움직임 중앙값)."""
    rep = repeated(diffs)
    out = []
    for s in range(int(np.ceil((len(diffs) + 1) / fps))):
        a, b = int(round(s * fps)), min(len(diffs), int(round((s + 1) * fps)))
        nd = diffs[a:b][diffs[a:b] >= DUP_DIFF]
        out.append({"second": s, "dups": int(rep[a:b].sum()), "motion": round(float(np.median(nd)) if len(nd) else 0.0, 2)})
    return out


def detect(path: str | Path) -> dict:
    fps, diffs = frame_diffs(path)
    secs = per_second(fps, diffs)
    flag = [x["dups"] >= 1 for x in secs]
    ranges, cur = [], None
    for x, f in zip(secs, flag):
        if f:
            if cur and x["second"] - cur["end"] <= 1:
                cur["end"] = x["second"] + 1
                cur["dups"] += x["dups"]
            else:
                cur = {"start": x["second"], "end": x["second"] + 1, "dups": x["dups"]}
                ranges.append(cur)
    # 2초 이상 이어지고, 영상의 나머지 움직이는 구간에는 복제가 거의 없을 때만 편집 흔적으로 본다
    out = []
    for r in ranges:
        inside = [x for x in secs if r["start"] <= x["second"] < r["end"]]
        outside = [x for x in secs if not (r["start"] <= x["second"] < r["end"])]
        rate_in = r["dups"] / max(1, len(inside))
        rate_out = np.mean([x["dups"] for x in outside]) if outside else 0.0
        if r["end"] - r["start"] >= 2 and rate_in >= 1 and rate_in >= 4 * rate_out:
            out.append({"start_s": float(r["start"]), "end_s": float(r["end"]), "dups_per_s": round(rate_in, 1),
                        "outside_per_s": round(float(rate_out), 2)})
    n = len(secs)
    whole = bool(out and sum(r["end_s"] - r["start_s"] for r in out) >= 0.9 * n)
    return {"native_fps": round(fps, 3), "per_second": secs, "ranges": [] if whole else out,
            "whole_video_converted": whole, "whole_dups_per_s": out[0]["dups_per_s"] if whole else None}


def messages(r: dict) -> list[str]:
    """결과 화면 경고 문구."""
    if r["whole_video_converted"]:
        return [f"영상 전체에서 원본 프레임이 일정하게 반복됩니다(초당 약 {r['whole_dups_per_s']:.0f}개). "
                f"다른 프레임레이트로 만든 영상을 {r['native_fps']:.0f}fps로 변환한 흔적입니다. "
                "영상 전체가 한 출처라 이어 붙인 경계는 아닙니다."]
    return [f"{x['start_s']:.0f}~{x['end_s']:.0f}초: 원본 프레임이 반복됩니다(초당 {x['dups_per_s']:.1f}개, 나머지 구간 "
            f"{x['outside_per_s']:.1f}개). 프레임레이트가 다른 영상을 이어 붙였을 때 생기는 편집 흔적입니다. "
            "AI 생성의 직접 증거는 아니지만 이 구간이 다른 출처에서 왔을 가능성이 큽니다." for x in r["ranges"]]


if __name__ == "__main__":
    import json
    import sys
    r = detect(sys.argv[1])
    for x in r["per_second"]:
        print(x)
    print(json.dumps(r["ranges"], ensure_ascii=False))
    for m in messages(r):
        print(m)
