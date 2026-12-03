"""실패 사례 후보를 자동으로 골라 그림과 함께 reports/results/failures/ 에 쓴다 (T12).

고르는 기준 (테스트 CRF 18, 배포 모델):
  1) 영상별 tIoU가 가장 낮은 일반 혼합 영상
  2) C1(실제+실제)에서 오탐이 가장 많은 영상 — 장면 전환 지름길 의심
  3) 검출률이 가장 낮은 생성기의 AI 구간이 놓친 예
  4) 압축(CRF 35)에서 점수가 가장 크게 떨어진 영상
각 사례: 정답·예측 타임라인 그림 + 문제 구간의 프레임 4장. 원인 해석과 수정·재검증은 사람이 reports/1_baseline_failures.md에 쓴다.

    uv run python -m ml.failure_cases --model B3p_seed0
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from data.common import REPO, SOURCES_JSONL, read_jsonl
from data.render import render_mix
from ml.dataset import load_split
from ml.metrics import merge_positive, temporal_iou
from ml.preprocess import sample_frames
from ml.run_experiments import load_ckpt, video_records
from ml.train import predict_logits

OUT = REPO / "reports" / "results" / "failures"


def plot_case(rec: dict, rec35: dict | None, thr: float, title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=140)
    for a, b in rec["true"]:
        ax.axvspan(a, b, color="#d9413f", alpha=0.18, lw=0)
    for p in rec["entry"]["sources"][1:]:
        ax.axvline(p["start_s"], color="#888", lw=0.6, ls=":")
    mids = [(a + b) / 2 for a, b in rec["bounds"]]
    ax.plot(mids, rec["prob"] * 100, "-o", ms=2.5, color="#1f3a5f", label="예측 점수 (CRF 18)")
    if rec35 is not None:
        ax.plot(mids, rec35["prob"] * 100, "-", lw=1, color="#de7b25", label="예측 점수 (CRF 35)")
    ax.axhline(thr * 100, color="#d9413f", ls="--", lw=1, label=f"임계값 {thr * 100:.0f}")
    ax.set_ylim(-3, 103)
    ax.set_xlim(0, rec["entry"]["duration_s"])
    ax.set_xlabel("시간 (초)   · 붉은 배경 = 정답 AI 구간, 점선 = 조각 경계")
    ax.set_ylabel("점수")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def frame_strip(entry: dict, times: list[float], path: Path):
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        v = render_mix(entry, None, Path(td) / "v.mp4")
        ts, frames, _ = sample_frames(v)
    idx = [int(np.clip(round(t * 4), 0, len(frames) - 1)) for t in times]
    strip = np.concatenate([frames[i] for i in idx], axis=1)
    Image.fromarray(strip).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="B3p_seed0")
    args = ap.parse_args()
    name, seed = args.model.rsplit("_seed", 1)
    model, meta = load_ckpt(name, int(seed))
    T, thr = meta["temperature"], meta["val_best_threshold"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    d18, d35 = load_split("test", 18), load_split("test", 35)
    r18 = {r["video_id"]: r for r in video_records(d18, predict_logits(model, d18, dev), T)}
    r35 = {r["video_id"]: r for r in video_records(d35, predict_logits(model, d35, dev), T)}
    src = {s["source_id"]: s for s in read_jsonl(SOURCES_JSONL)}
    OUT.mkdir(parents=True, exist_ok=True)

    def tiou(r):
        return temporal_iou(merge_positive(r["bounds"], r["prob"] >= thr), r["true"])

    cases = []
    mix = [r for r in r18.values() if r["control"] in (None, "C4_genre_matched")]
    worst = min(mix, key=tiou)
    cases.append(("worst_mix", worst, f"일반 혼합 중 tIoU 최저 ({tiou(worst):.2f})"))
    c1 = [r for r in r18.values() if r["control"] == "C1_real_real"]
    if c1:
        fp = max(c1, key=lambda r: int((r["prob"] >= thr).sum()))
        cases.append(("c1_false_positive", fp, f"C1 실제+실제 중 오탐 최다 ({int((fp['prob'] >= thr).sum())}구간)"))
    # 생성기별 검출률
    miss = {}
    for r in r18.values():
        for k, (a, b) in enumerate(r["bounds"]):
            if r["ratio"][k] < 0.5:
                continue
            best = max(r["entry"]["sources"], key=lambda s: max(0.0, min(b, s["end_s"]) - max(a, s["start_s"])))
            g = src[best["id"]]["generator_id"]
            hit, tot, ex = miss.get(g, (0, 0, None))
            ok = r["prob"][k] >= thr
            miss[g] = (hit + ok, tot + 1, ex if ex or ok else (r, k))
    g_worst = min((g for g in miss if miss[g][1] >= 5), key=lambda g: miss[g][0] / miss[g][1])
    if miss[g_worst][2]:
        r, _ = miss[g_worst][2]
        cases.append((f"missed_{g_worst}", r, f"검출률 최저 생성기 {g_worst} ({miss[g_worst][0]}/{miss[g_worst][1]})"))
    drop = max(mix, key=lambda r: float(np.nanmean(r["prob"] - r35[r["video_id"]]["prob"])) if r["video_id"] in r35 else -1)
    cases.append(("compression_drop", drop, "CRF 35에서 점수가 가장 크게 떨어진 영상"))

    index = []
    for key, r, title in cases:
        plot_case(r, r35.get(r["video_id"]), thr, f"{title} — {r['video_id']}", OUT / f"{key}.png")
        # 문제 구간: 오분류된 구간 중 앞쪽 4개(없으면 앞 4구간)
        wrong = [k for k in range(len(r["bounds"])) if (r["prob"][k] >= thr) != (r["ratio"][k] >= 0.5)]
        ks = (wrong or list(range(len(r["bounds"]))))[:4]
        frame_strip(r["entry"], [r["bounds"][k][0] + 0.5 for k in ks], OUT / f"{key}_frames.png")
        index.append({"case": key, "title": title, "video_id": r["video_id"], "tiou": tiou(r),
                      "wrong_segments": [{"t": r["bounds"][k][0], "score": round(float(r["prob"][k]) * 100, 1),
                                          "true_ai_ratio": float(r["ratio"][k])} for k in wrong[:12]],
                      "sources": [{"id": p["id"], "start": p["start_s"], "end": p["end_s"], "label": p["label"],
                                   "generator": src[p["id"]]["generator_id"], "genre": src[p["id"]]["genre"]}
                                  for p in r["entry"]["sources"]]})
    (OUT / "cases.json").write_text(json.dumps({"model": args.model, "threshold": thr, "cases": index,
                                                "generator_recall": {g: f"{h}/{t}" for g, (h, t, _) in miss.items()}},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[failures] {len(cases)}건 → {OUT}")


if __name__ == "__main__":
    main()
