"""2차 학습 전체 과정: Wan 영상이 목표 개수만큼 모이면 생성을 멈추고 → 정규화 → 원본 추가 → 혼합 레시피 추가
→ 특징 캐시(새 혼합 CRF 4종 + 전체 train 화질 저하 버전) → B4 학습(seed 3개) → 1차(B3′)와 비교 평가.

    uv run python -m ml.round2 --wan-target 80
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch

from data.common import DATA, REPO, read_jsonl

PY = [sys.executable, "-m"]


def run(args: list[str]):
    print(f"[round2] ▶ {' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run(PY + args)
    print(f"[round2] {'✓' if r.returncode == 0 else '✗'} ({(time.time() - t0) / 60:.1f}분)", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)


def wait_for_wan(target: int):
    d = DATA / "raw" / "modern" / "wan21"
    while True:
        n = len([p for p in d.glob("wan21_*.mp4") if ".tmp" not in p.name])
        if n >= target:
            break
        print(f"[round2] Wan {n}/{target}개, 대기", flush=True)
        time.sleep(120)
    # 생성 프로세스 종료(GPU를 비운다)
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'data.gen_wan' } | "
                    "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"], check=False)
    for p in d.glob("*.tmp.mp4"):
        p.unlink(missing_ok=True)
    print(f"[round2] Wan 생성 중단, {target}개 이상 확보", flush=True)


def compare():
    """1차(B3′)와 2차(B4)를 기존 테스트 / 새 테스트(v2) / 새 원본 종류별로 비교."""
    from ml.dataset import load_split
    from ml.metrics import evaluate
    from ml.run_experiments import load_ckpt, video_records
    from ml.train import predict_logits
    out = {}
    d = load_split("test", 18)
    groups = {"기존 테스트(2023년 생성기·Kinetics)": lambda v: not v.startswith("v2_"),
              "새 테스트(DAVIS 실제·Wan 2.1 AI 포함)": lambda v: v.startswith("v2_")}
    for m in ("B3p", "B4"):
        for seed in (0, 1, 2):
            ck = load_ckpt(m, seed)
            if ck is None:
                continue
            model, meta = ck
            recs = video_records(d, predict_logits(model.to("cuda"), d, "cuda"), meta["temperature"])
            for g, f in groups.items():
                sub = [r for r in recs if f(r["video_id"])]
                if not sub:
                    continue
                e = evaluate(sub, meta["val_best_threshold"])
                ratio = np.concatenate([r["ratio"] for r in sub])
                prob = np.concatenate([r["prob"] for r in sub])
                ok = ~np.isnan(ratio) & ~np.isnan(prob)
                y, pr = ratio[ok] >= 0.5, prob[ok] >= meta["val_best_threshold"]
                e["accuracy"] = float((y == pr).mean())
                e["real_fpr"] = float(pr[~y].mean()) if (~y).any() else float("nan")
                e["ai_recall"] = float(pr[y].mean()) if y.any() else float("nan")
                out.setdefault(m, {}).setdefault(g, []).append(e)
    summary = {m: {g: {k: float(np.mean([e[k] for e in es])) for k in ("accuracy", "segment_f1", "segment_auroc",
                                                                        "real_fpr", "ai_recall", "temporal_iou")}
                   for g, es in gs.items()} for m, gs in out.items()}
    (REPO / "reports" / "results" / "round2_compare.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for m, gs in summary.items():
        for g, v in gs.items():
            print(f"[round2] {m} | {g} | 정확도 {v['accuracy']:.3f} F1 {v['segment_f1']:.3f} AUROC {v['segment_auroc']:.3f} "
                  f"실제오탐 {v['real_fpr']:.3f} AI검출 {v['ai_recall']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wan-target", type=int, default=80)
    ap.add_argument("--from-step", default="wait", choices=["wait", "data", "cache", "train", "compare"])
    args = ap.parse_args()
    steps = ["wait", "data", "cache", "train", "compare"]
    start = steps.index(args.from_step)
    if start <= 0:
        wait_for_wan(args.wan_target)
    if start <= 1:
        run(["data.normalize"])
        run(["data.extend_sources"])
        run(["data.extend_manifest", "--n", "800"])
        run(["data.validate", "--render-samples", "6"])
    if start <= 2:
        run(["ml.cache_features", "--workers", "12"])                       # 새 v2 혼합 × CRF 18/23/28/35
        run(["ml.cache_features", "--workers", "12", "--split", "train", "--crf", "123"])  # train 화질 저하 버전
    if start <= 3:
        run(["ml.train", "--model", "B4", "--seeds", "0", "1", "2"])
    compare()
    print("[round2] 끝", flush=True)


if __name__ == "__main__":
    main()
