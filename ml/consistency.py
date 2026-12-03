"""영상 내부 일관성: 같은 카메라로 찍은 영상이라면 센서 노이즈 수준이 영상 안에서 크게 바뀌지 않는다.

실제 촬영본 뒤에 AI 연장(image-to-video)을 붙이면 장면·색감은 그대로 이어지지만, 노이즈는 생성기가 새로 그리므로
수준이 갑자기 바뀐다(생성기에 따라 매끈해지거나 거칠어진다). 절대값이 아니라 **같은 영상의 앞부분과 비교**하므로
생성기마다 방향이 달라도 상관없다.

측정: 원본 해상도 회색조에서 (원본 − 가우시안 σ1) 잔차의 로버스트 표준편차(MAD×1.4826)를
평탄하고 포화되지 않은 영역에서만 잰다. 검은 띠(레터·필러박스)는 먼저 잘라 낸다.
변화점: 1초 단위 log 노이즈에서, 경계 앞뒤 중앙값 차이가 양쪽 구간 안의 흔들림보다 충분히 큰 지점을 찾는다.

    uv run python -m ml.consistency <영상>
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

STEP_FPS = 10        # 초당 10프레임만 잰다
MIN_SIDE_S = 2       # 구간 밖(나머지) 최소 길이(초)
MIN_INSIDE_S = 2     # 다른 구간 최소 길이(초)
MIN_RATIO = 2.0      # 노이즈 수준이 2배 이상(또는 1/2 이하) 바뀌어야 표시
MIN_SEP = 2.5        # 차이 / 구간 안 흔들림
NOISE_FLOOR = 0.01


def _content_box(frames: list[np.ndarray]) -> tuple[int, int, int, int]:
    """여러 프레임 평균에서 거의 검은 테두리를 잘라 낸 영역 (y0, y1, x0, x1)."""
    m = np.mean([f.astype(np.float32) for f in frames], axis=0)
    rows = np.flatnonzero(m.mean(1) > 12)
    cols = np.flatnonzero(m.mean(0) > 12)
    if len(rows) < 16 or len(cols) < 16:
        return 0, m.shape[0], 0, m.shape[1]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def noise_level(g: np.ndarray) -> float:
    r = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    gb = cv2.GaussianBlur(g, (0, 0), 2)
    mag = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1))
    ok = (g > 20) & (g < 235)  # 포화된 영역은 노이즈가 잘려 나간다
    if ok.sum() < 1000:
        return float("nan")
    flat = ok & (mag < np.percentile(mag[ok], 30))
    v = r[flat]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def per_second(path: str | Path) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / STEP_FPS))
    grays, times, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if max(g.shape) > 1920:  # 4K는 반으로(노이즈 수준 비교에는 같은 영상 안에서만 일관되면 된다)
                g = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
            grays.append(g)
            times.append(i / fps)
        i += 1
    cap.release()
    if not grays:
        return np.zeros(0), fps
    y0, y1, x0, x1 = _content_box(grays[:: max(1, len(grays) // 20)])
    vals = np.array([noise_level(g[y0:y1, x0:x1].astype(np.float32)) for g in grays])
    times = np.array(times)
    n = int(np.ceil(times[-1] + 1e-6)) if len(times) else 0
    sec = np.array([np.nanmedian(vals[(times >= s) & (times < s + 1)]) if ((times >= s) & (times < s + 1)).any()
                    else np.nan for s in range(max(n, 1))])
    return sec, fps


def _score(inside: np.ndarray, outside: np.ndarray):
    a, c = outside[~np.isnan(outside)], inside[~np.isnan(inside)]
    if len(a) < MIN_SIDE_S or len(c) < MIN_INSIDE_S:
        return None
    diff = np.median(c) - np.median(a)
    spread = max(np.median(np.abs(a - np.median(a))), np.median(np.abs(c - np.median(c))), 0.05)
    return abs(diff) / spread, diff


def detect_from(sec: np.ndarray) -> dict:
    """1초 노이즈 → 가장 뚜렷한 '다른 구간' [at_s, end_s).
    끝까지 이어지면(연장) end_s = 영상 끝, 처음부터면(앞 삽입) at_s = 0, 가운데면 중간 삽입.
    구간 밖(나머지 영상)과 비교하므로 세 경우를 같은 기준으로 본다."""
    out = {"noise_per_s": [None if np.isnan(v) else round(float(v), 4) for v in sec], "change": None}
    lv = np.log(np.clip(sec, NOISE_FLOOR, None))  # 0.01 미만은 "노이즈 없음"으로 같게 본다
    n = len(lv)
    best = None
    for b1 in range(0, n):
        for b2 in range(b1 + MIN_INSIDE_S, n + 1):
            if b1 == 0 and b2 == n:
                continue
            r = _score(lv[b1:b2], np.concatenate([lv[:b1], lv[b2:]]))
            if r and (best is None or r[0] > best[2]):
                best = (b1, b2, r[0], r[1])
    if best:
        b1, b2, sep, diff = best
        ratio = float(np.exp(diff))
        out["best"] = {"at_s": b1, "end_s": b2, "ratio": round(ratio, 3), "sep": round(float(sep), 2)}
        if (ratio >= MIN_RATIO or ratio <= 1 / MIN_RATIO) and sep >= MIN_SEP:
            rest = np.concatenate([sec[:b1], sec[b2:]])
            out["change"] = {"at_s": float(b1), "end_s": float(b2), "before": round(float(np.nanmedian(rest)), 4),
                             "after": round(float(np.nanmedian(sec[b1:b2])), 4), "ratio": round(ratio, 3),
                             "sep": round(float(sep), 2)}
    return out


def detect(path: str | Path) -> dict:
    sec, _ = per_second(path)
    return detect_from(sec)


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(detect(sys.argv[1]), ensure_ascii=False))
