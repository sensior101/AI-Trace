"""실제 vs AI 원본의 저수준 통계 비교 → data/SHORTCUT_CHECK.md.

정규화가 끝난 원본(8fps·320×180·CRF 18)에서 잰다. 차이가 큰 통계는 모델이 생성 흔적 대신 쓸 수 있는 지름길 후보다.
각 통계마다 "그 값 하나만으로 실제/AI를 가르는 AUROC"를 함께 적는다(0.5 = 구분 못 함, 1.0 = 완전히 구분).

    uv run python -m data.shortcut_check
"""
from __future__ import annotations

import collections
import statistics as st

import numpy as np

from data.common import DATA, REPO, SOURCES_JSONL, read_jsonl
from ml.metrics import auroc


def clip_stats(path) -> dict:
    import av
    frames = []
    with av.open(str(path)) as c:
        bitrate = (c.bit_rate or 0) / 1000
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24").astype(np.float32))
    v = np.stack(frames)
    gray = v.mean(-1)
    mx, mn = v.max(-1), v.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    motion = np.abs(np.diff(gray, axis=0)).mean() if len(v) > 1 else 0.0
    lap = np.abs(gray[:, 1:-1, 1:-1] * 4 - gray[:, :-2, 1:-1] - gray[:, 2:, 1:-1] - gray[:, 1:-1, :-2] - gray[:, 1:-1, 2:])
    return {"밝기": float(gray.mean()), "대비(표준편차)": float(gray.std()), "채도": float(sat.mean()),
            "움직임(프레임 차)": float(motion), "선명도(라플라시안)": float(lap.mean()), "비트레이트(kbps)": float(bitrate)}


def main():
    src = read_jsonl(SOURCES_JSONL)
    rows = []
    for i, s in enumerate(src):
        rows.append({"label": s["label"], "gen": s["generator_id"] or "실제(Kinetics)", **clip_stats(DATA / s["path"]),
                     "원본 fps": s["native_fps"], "원본 가로(px)": s["native_size"][0], "길이(초)": s["duration_s"]})
        if (i + 1) % 60 == 0:
            print(f"[shortcut] {i + 1}/{len(src)}", flush=True)
    keys = [k for k in rows[0] if k not in ("label", "gen")]
    y = np.array([r["label"] for r in rows])
    L = ["# 지름길 점검 (원본 저수준 통계)", "", "`uv run python -m data.shortcut_check`가 생성. 정규화된 원본 360개 기준.",
         "단일 통계 AUROC는 그 값 하나로 실제/AI를 가를 때의 성능이다. **0.5에서 멀수록(특히 0.75 이상 또는 0.25 이하) 지름길 위험**이 크다.", "",
         "| 통계 | 실제 중앙값 | AI 중앙값 | 단일 통계 AUROC |", "|---|---|---|---|"]
    flagged = []
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        a = auroc(y, vals)
        sep = max(a, 1 - a)
        if sep >= 0.75:
            flagged.append((k, a))
        L.append(f"| {k} | {np.median(vals[y == 0]):.2f} | {np.median(vals[y == 1]):.2f} | {a:.3f}{' ⚠' if sep >= 0.75 else ''} |")
    L += ["", "## 생성기별 중앙값", "", "| 생성기 | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["gen"]].append(r)
    for g in sorted(by, key=lambda g: (g != "실제(Kinetics)", g)):
        L.append(f"| {g} | {len(by[g])} | " + " | ".join(f"{st.median(r[k] for r in by[g]):.1f}" for k in keys) + " |")
    L += ["", "## 해석", ""]
    if flagged:
        L += [f"- 단일 통계만으로 실제/AI가 상당히 갈리는 항목: " + ", ".join(f"{k}(AUROC {a:.2f})" for k, a in flagged) + ".",
              "  모델이 이 차이를 이용할 수 있다. 원본 fps·가로·길이는 정규화 뒤 영상에는 직접 남지 않지만, "
              "원래 해상도가 높을수록 축소 후 더 선명해지고, 원본 길이는 조각 길이에 영향을 준다(조각 길이는 혼합 단계에서 맞췄다).",
              "- 결과 해석 시 이 항목들을 지름길 후보로 명시하고, 대조군(C1~C4)·생성기별 결과와 함께 본다."]
    else:
        L += ["- 단일 통계 AUROC가 0.75를 넘는 항목이 없다. 저수준 통계 하나로는 실제/AI가 잘 갈리지 않는다."]
    (REPO / "data" / "SHORTCUT_CHECK.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[shortcut] → data/SHORTCUT_CHECK.md, 경고 항목:", [k for k, _ in flagged])


if __name__ == "__main__":
    main()
