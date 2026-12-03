"""E4 · 미학습 생성기 일반화 (leave-one-generator-out, 기존 특징 캐시 재사용).

생성기 G마다: G의 클립이 하나라도 들어간 train 영상을 모두 빼고 B3′를 다시 학습(seed 0) →
테스트에서 G가 주로 덮는 AI 구간의 검출률을, 전체 데이터로 학습한 B3′ seed 0과 비교한다.
검증 세트는 그대로 쓴다(검증에도 G가 섞여 있으므로 early stopping은 G를 약간 본다 — 한계로 적는다).

    uv run python -m ml.e4_holdout --generators Sora Gen2 ModelScope
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from data.common import REPO, SOURCES_JSONL, read_jsonl
from ml.dataset import load_split
from ml.run_experiments import load_ckpt, video_records
from ml.train import CONFIGS, predict_logits, train_one

OUT = REPO / "reports" / "results" / "e4_holdout.json"


def gen_segments(recs, src, gen, thr):
    """테스트에서 G가 주로 덮는 AI 구간들의 (검출 여부, 확률)."""
    hit = []
    for r in recs:
        for k, (a, b) in enumerate(r["bounds"]):
            if np.isnan(r["prob"][k]) or r["ratio"][k] < 0.5:
                continue
            best = max(r["entry"]["sources"], key=lambda s: max(0.0, min(b, s["end_s"]) - max(a, s["start_s"])))
            if src[best["id"]]["generator_id"] == gen:
                hit.append(float(r["prob"][k]))
    p = np.array(hit)
    return {"n_segments": len(p), "recall": float((p >= thr).mean()) if len(p) else float("nan"),
            "mean_score": float(p.mean() * 100) if len(p) else float("nan")}


def real_fpr(recs, thr):
    p = np.concatenate([r["prob"][(r["ratio"] < 0.5) & ~np.isnan(r["prob"])] for r in recs])
    return float((p >= thr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generators", nargs="+", default=["Sora", "Gen2", "ModelScope"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        write_md()
        return
    from tools.gpu_lock import gpu_lock

    src = {s["source_id"]: s for s in read_jsonl(SOURCES_JSONL)}
    crfs = CONFIGS["B3p"]["crfs"]
    full_train = [load_split("train", c) for c in crfs]
    val = load_split("val", 18)
    test = load_split("test", 18)
    full, meta = load_ckpt("B3p", 0)
    res = {"created": time.strftime("%Y-%m-%d %H:%M"), "base_model": "B3p seed 0", "runs": {}}
    with gpu_lock("ml:e4_holdout"):
        base_recs = video_records(test, predict_logits(full.to(args.device), test, args.device), meta["temperature"])
        for g in args.generators:
            keep = {v["video_id"] for v in full_train[0].videos
                    if not any(src[p["id"]]["generator_id"] == g for p in v["entry"]["sources"])}
            tr = [load_split("train", c, keep) for c in crfs]
            r = train_one("B3p", 0, tr, val, args.device)
            thr = r["val_best_threshold"]
            recs = video_records(test, predict_logits(r["model"], test, args.device), r["temperature"])
            res["runs"][g] = {
                "train_videos_kept": len(keep), "train_videos_total": len(full_train[0].videos),
                "heldout": gen_segments(recs, src, g, thr), "full_model": gen_segments(base_recs, src, g, meta["val_best_threshold"]),
                "heldout_real_fpr": real_fpr(recs, thr), "full_real_fpr": real_fpr(base_recs, meta["val_best_threshold"]),
                "heldout_threshold": thr}
            h, f = res["runs"][g]["heldout"], res["runs"][g]["full_model"]
            print(f"[E4] {g}: train {len(keep)}/{len(full_train[0].videos)}개, 검출률 미학습 {h['recall']:.3f} vs 학습 {f['recall']:.3f} "
                  f"(구간 {h['n_segments']}), 실제 오탐 {res['runs'][g]['heldout_real_fpr']:.3f}", flush=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md()
    print(f"[E4] → {OUT}, reports/results/E4.md")



def write_md():
    """reports/e4_holdout.json → reports/results/E4.md (재학습 없이 표만 다시 만든다: python -m ml.e4_holdout --report-only)."""
    res = json.loads(OUT.read_text(encoding="utf-8"))
    L = ["# E4 · 미학습 생성기 일반화", "", f"`uv run python -m ml.e4_holdout`가 {res['created']}에 생성. 손으로 고치지 않는다.", "",
         "생성기 G가 들어간 train 영상을 모두 빼고 B3′(seed 0)를 다시 학습한 뒤, 테스트에서 G가 주로 덮는 AI 구간의 검출률을 "
         "전체 데이터로 학습한 B3′ seed 0과 비교한다(각자 검증 최적 임계값).", "",
         "| 빼낸 생성기 | 남은 train 영상 | 구간 수 | 검출률(미학습) | 검출률(학습) | 실제 오탐률(미학습/학습) |", "|---|---|---|---|---|---|"]
    for g, r in res["runs"].items():
        L.append(f"| {g} | {r['train_videos_kept']}/{r['train_videos_total']} | {r['heldout']['n_segments']} | "
                 f"{r['heldout']['recall']:.3f} | {r['full_model']['recall']:.3f} | {r['heldout_real_fpr']:.3f} / {r['full_real_fpr']:.3f} |")
    L += ["", "한계: 검증 세트에는 빼낸 생성기가 남아 있어 early stopping·임계값 선택에 그 생성기가 간접적으로 쓰였다. "
          "생성기당 테스트 원본은 2~3개뿐이다. 미학습 생성기를 잘 잡는 것이 생성 흔적 일반화 때문인지, "
          "AI 영상 전반의 내용·화풍(실패 사례 1·2의 내용 지름길) 때문인지는 이 실험으로 구분할 수 없다.", ""]
    (REPO / "reports" / "results" / "E4.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
