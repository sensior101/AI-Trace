"""세부 테스트 결과 보고서 → reports/results/DETAILED.md, reports/results/detailed.json

모델(B0·B1·B3′·B1r·B3r) × seed(0·1·2) × 테스트 CRF(18·23·28·35)마다:
  구간 정확도(accuracy)·정밀도·재현율·F1·AUROC·영상별 tIoU·경계 MAE·ECE, 혼동행렬(TP/FP/FN/TN)
  — 검증 최적 임계값과 UI 기준 80점 두 가지
시간:
  - 학습 시간: 같은 설정으로 다시 학습해 잰다(체크포인트는 저장하지 않음 — 기존 결과 그대로). 에폭 수, 에폭당 시간 포함
  - 테스트 추론 시간: 테스트 150개 영상(특징 캐시 기준) 전체를 점수 매기는 시간
  - 끝까지(영상 → 결과) 추론 시간: reports/results/inference_perf.json(웹 데모와 같은 predict())

    uv run python -m ml.detailed_report            # 학습 시간 재측정 포함 (약 10분)
    uv run python -m ml.detailed_report --no-retrain
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from data.common import REPO
from ml.dataset import load_split
from ml.metrics import binary_labels, evaluate
from ml.run_experiments import MODELS, NAMES, TEST_CRFS, load_ckpt, video_records
from ml.train import CONFIGS, predict_logits, train_one

OUT = REPO / "reports" / "results"


def confusion(recs, thr):
    r = np.concatenate([v["ratio"] for v in recs])
    p = np.concatenate([v["prob"] for v in recs])
    ok = ~np.isnan(r) & ~np.isnan(p)
    y, pr = binary_labels(r[ok]).astype(bool), p[ok] >= thr
    tp, fp, fn, tn = int((y & pr).sum()), int((~y & pr).sum()), int((y & ~pr).sum()), int((~y & ~pr).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
            "specificity": tn / max(1, tn + fp)}


def ms(vals):
    vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))


def f(v, d=3):
    m, s = v
    return "—" if math.isnan(m) else f"{m:.{d}f} ± {s:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-retrain", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from tools.gpu_lock import gpu_lock

    tests = {c: load_split("test", c) for c in TEST_CRFS}
    D = {"created": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         "n_test_videos": len(tests[18].videos), "n_test_segments": int((~np.isnan(tests[18].target)).sum()),
         "runs": {}, "train_time": {}, "infer_time": {}}
    with gpu_lock("ml:detailed_report"):
        for m in MODELS:
            for seed in (0, 1, 2):
                ck = load_ckpt(m, seed)
                if ck is None:
                    continue
                model, meta = ck
                model.to(args.device)
                T, thr = meta["temperature"], meta["val_best_threshold"]
                for c, d in tests.items():
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    logits = predict_logits(model, d, args.device)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    recs = video_records(d, logits, T)
                    run = {"threshold": thr}
                    for mode, th in (("val_thr", thr), ("ui80", 0.8)):
                        run[mode] = evaluate(recs, th) | confusion(recs, th)
                    D["runs"][f"{m}|{seed}|{c}"] = run
                    D["infer_time"].setdefault(m, []).append(dt)
                hist = json.loads((REPO / "reports" / "results" / "train" / f"{m}_seed{seed}.json").read_text(encoding="utf-8"))["history"]
                D["train_time"].setdefault(m, {})[str(seed)] = {"epochs_run": len(hist),
                                                                 "best_epoch": int(np.argmax([h["val_f1"] for h in hist])) + 1}
            print(f"[detail] {m} 평가 완료", flush=True)

        if not args.no_retrain:
            from ml.train import CONFIGS as C
            train_cache = {}
            val = load_split("val", 18)
            for m in MODELS:
                crfs = tuple(C[m]["crfs"])
                if crfs not in train_cache:
                    train_cache[crfs] = [load_split("train", c) for c in crfs]
                for seed in (0, 1, 2):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    r = train_one(m, seed, train_cache[crfs], val, args.device)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    e = len(r["history"])
                    D["train_time"][m][str(seed)].update({"seconds": dt, "epochs_rerun": e, "sec_per_epoch": dt / e,
                                                         "params": sum(p.numel() for p in r["model"].parameters())})
                    print(f"[detail] {m} seed {seed} 학습 {dt:.1f}s ({e}에폭)", flush=True)

    perf = json.loads((REPO / "reports" / "results" / "inference_perf.json").read_text(encoding="utf-8"))
    D["end_to_end"] = perf
    (OUT / "detailed.json").write_text(json.dumps(D, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(D)
    print("[detail] → reports/results/DETAILED.md")


def write_md(D):
    L = ["# 세부 테스트 결과", "", f"`uv run python -m ml.detailed_report`가 {D['created']}에 생성. 손으로 고치지 않는다.",
         f"GPU {D['gpu']}. 테스트 혼합 영상 {D['n_test_videos']}개, 1초 구간 {D['n_test_segments']}개. "
         "값은 seed 0·1·2의 평균 ± 표준편차. 구간 정답 = 구간 안 AI 프레임 비율 ≥ 0.5.", ""]

    def agg(m, c, mode, key):
        return ms([D["runs"][f"{m}|{s}|{c}"][mode][key] for s in (0, 1, 2) if f"{m}|{s}|{c}" in D["runs"]])

    for mode, title in (("val_thr", "검증 최적 임계값 (주 결과)"), ("ui80", "UI 기준 80점")):
        L += [f"## 1. 정확도 지표 — {title}, CRF 18", "",
              "| 모델 | 정확도 | 정밀도 | 재현율 | 특이도 | F1 | AUROC | tIoU | 경계 MAE(초) | ECE |", "|---|" + "---|" * 9]
        for m in MODELS:
            if f"{m}|0|18" not in D["runs"]:
                continue
            row = [agg(m, 18, mode, k) for k in ("accuracy", "segment_precision", "segment_recall", "specificity",
                                                  "segment_f1", "segment_auroc", "temporal_iou", "boundary_mae_s", "ece")]
            L.append(f"| {NAMES[m]} | " + " | ".join(f(x) for x in row) + " |")
        L.append("")

    L += ["## 2. 압축 조건별 정확도 / F1 (검증 최적 임계값)", "",
          "| 모델 | " + " | ".join(f"CRF {c}" for c in TEST_CRFS) + " |", "|---|" + "---|" * len(TEST_CRFS)]
    for m in MODELS:
        if f"{m}|0|18" in D["runs"]:
            L.append(f"| {NAMES[m]} | " + " | ".join(
                f"{f(agg(m, c, 'val_thr', 'accuracy'))} / {f(agg(m, c, 'val_thr', 'segment_f1'))}" for c in TEST_CRFS) + " |")
    L.append("")

    L += ["## 3. seed별 결과 (CRF 18, 검증 최적 임계값)", "",
          "| 모델 | seed | 임계값 | 정확도 | F1 | AUROC | tIoU | TP | FP | FN | TN |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for s in (0, 1, 2):
            k = f"{m}|{s}|18"
            if k not in D["runs"]:
                continue
            r = D["runs"][k]["val_thr"]
            L.append(f"| {NAMES[m]} | {s} | {D['runs'][k]['threshold']:.2f} | {r['accuracy']:.3f} | {r['segment_f1']:.3f} | "
                     f"{r['segment_auroc']:.3f} | {r['temporal_iou']:.3f} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} |")
    L.append("")

    L += ["## 4. 시간", "", "### 학습 (특징 캐시 위에서, 기존과 같은 설정으로 다시 학습해 측정)", "",
          "| 모델 | 파라미터 | 압축 증강 | seed별 학습 시간(초) | 에폭 수 | 에폭당(초) |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        tt = D["train_time"].get(m, {})
        if not tt or "seconds" not in tt.get("0", {}):
            continue
        secs = " / ".join(f"{tt[s]['seconds']:.1f}" for s in ("0", "1", "2") if s in tt)
        eps = " / ".join(str(tt[s]["epochs_rerun"]) for s in ("0", "1", "2") if s in tt)
        spe = np.mean([tt[s]["sec_per_epoch"] for s in ("0", "1", "2") if s in tt])
        L.append(f"| {NAMES[m]} | {tt['0']['params']:,} | {'CRF 4종' if len(CONFIGS[m]['crfs']) > 1 else 'CRF 18'} | "
                 f"{secs} | {eps} | {spe:.2f} |")
    L += ["", "### 테스트 추론 (특징 캐시 → 점수, 테스트 150개 영상 · CRF 하나)", "", "| 모델 | 평균(초) | 1초 구간당(ms) |", "|---|---|---|"]
    for m, ts in D["infer_time"].items():
        L.append(f"| {NAMES[m]} | {np.mean(ts):.3f} | {np.mean(ts) / D['n_test_segments'] * 1000:.3f} |")
    e = D["end_to_end"]
    L += ["", "### 끝까지 추론 (업로드 영상 → 정규화·CLIP·점수·근거, 웹 데모와 같은 경로)", "",
          f"- 영상 `{e['video_id']}` {e['duration_s']}초, 모델 {e['model']}",
          f"- 첫 실행(모델 로드 포함) **{e['first_run_s']}초**, 이후 **{e['warm_run_s']}초**, 최대 VRAM **{e['peak_vram_mb']}MB**",
          f"- 구간 {e['segments']}개 중 근거 계산 {e['evidence_ready']}개 (점수 ≥ 60)", "",
          "### 데이터 준비 (한 번만, 실행 로그 기준 대략)", "",
          "- GenVideo-Val 목차 읽기 약 2초, AI 클립 320개 부분 추출 약 2분, Kinetics part_0(1.44GB) 다운로드 약 5분",
          "- 정규화 580개 약 4분, 혼합 레시피 1,000개 1초 미만",
          "- 특징 캐시 4,000개(혼합 1,000 × CRF 4종) **38.8분** (CPU 12작업자 렌더 + GPU CLIP)", ""]
    (OUT / "DETAILED.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
