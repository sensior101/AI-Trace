"""최신 생성기 시험 세트에서 모델 비교 (B3p·B4·B5, 외부 탐지기 CakeLens v5).

시험 영상: data.modern_sources.test_raw_names() — B5 학습에 쓰지 않은 AIGVDBench 생성기 16종 각 10개,
OpenVid-HD·GenBuster 실제 각 70개. 2차에서 학습에 넣은 Wan 2.1 직접 생성분과 휴대폰 영상은 뺀다.
영상 점수 = 1초 구간 점수의 평균(0~100).

    uv run python -m ml.compare_modern score              # CLIP 계열 → reports/results/modern_scores.csv (로컬)
    uv run python -m ml.compare_modern summary            # → reports/results/modern_compare.json
CakeLens 점수는 별도 환경 스크립트가 cake_scores.csv(group, label, video, cake_mean)로 쓰면 summary가 합친다.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "results"
SCORES = OUT / "modern_scores.csv"
CAKE = OUT / "cake_scores.csv"
MODELS = ["B3p_seed0", "B4_seed0", "B5_seed0", "B5_seed1", "B5_seed2", "B5c_seed0", "B5c_seed1", "B5c_seed2"]


def test_videos():
    from data.modern_sources import test_raw_names
    from ml.principles2 import groups_modern
    test = test_raw_names()
    return [(g, lab, p) for g, lab, ps in groups_modern() for p in ps
            if p.name in test and g not in ("ai_wan21", "real_phone")]


def cmd_score():
    import av
    import torch
    from ml.explain import score_fn
    from ml.features import FrameEncoder
    from ml.infer import CKPT_DIR
    from ml.models import build
    from ml.preprocess import normalize_video, sample_frames, to_clip_tensor
    from ml.windows import build_windows

    fns = {}
    for n in MODELS:
        ck = torch.load(CKPT_DIR / f"{n}.pt", map_location="cpu", weights_only=False)
        m = build(ck["model_name"])
        m.load_state_dict(ck["state_dict"])
        fns[n] = score_fn(m.eval(), float(ck["temperature"]))
    enc = FrameEncoder()
    rows = []
    for k, (g, lab, p) in enumerate(test_videos()):
        try:
            with av.open(str(p)) as c:
                dur = float(c.duration) / 1e6
            with tempfile.TemporaryDirectory() as td:
                times, frames, valid = sample_frames(normalize_video(p, Path(td) / "n.mp4"))
            x = torch.from_numpy(enc.encode(to_clip_tensor(frames)).astype(np.float32))
            w = build_windows("x", dur, times, valid)
            x = x[torch.from_numpy(w.idx)]
            r = {"group": g, "label": lab, "video": p.name}
            with torch.no_grad():
                for n, f in fns.items():
                    r[n] = float(f(x, torch.from_numpy(w.mask), torch.from_numpy(w.in_seg)).numpy().mean())
            rows.append(r)
        except Exception as e:  # noqa: BLE001
            print("건너뜀", p.name, e, flush=True)
        if k % 50 == 0:
            print(k, flush=True)
    with SCORES.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def cmd_summary():
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    d = pd.read_csv(SCORES)
    d["B5"] = d[["B5_seed0", "B5_seed1", "B5_seed2"]].mean(axis=1)
    cols = {"B3p": "B3p_seed0", "B4": "B4_seed0", "B5 (seed 3개 평균)": "B5"}
    if "B5c_seed0" in d:
        d["B5c"] = d[["B5c_seed0", "B5c_seed1", "B5c_seed2"]].mean(axis=1)
        cols["B5c (시험 사례 장면 제외, seed 3개 평균)"] = "B5c"
    if CAKE.exists():
        c = pd.read_csv(CAKE)[["group", "video", "cake_mean"]]
        d = d.merge(c, on=["group", "video"], how="left")  # 생성기마다 파일 이름이 겹친다
        cols["CakeLens v5"] = "cake_mean"
    out = {"n_ai": int((d.label == 1).sum()), "n_real": int((d.label == 0).sum()), "models": {}, "by_group": {}}
    for name, c in cols.items():
        x = d.dropna(subset=[c])
        out["models"][name] = {
            "auroc": round(float(roc_auc_score(x.label, x[c])), 3),
            "real_fpr@80": round(float((x[x.label == 0][c] >= 80).mean()), 3),
            "ai_recall@80": round(float((x[x.label == 1][c] >= 80).mean()), 3),
            "real_fpr@50": round(float((x[x.label == 0][c] >= 50).mean()), 3),
            "ai_recall@50": round(float((x[x.label == 1][c] >= 50).mean()), 3),
        }
    for g, x in d.groupby("group"):
        out["by_group"][g] = {name: round(float(x[c].mean()), 1) for name, c in cols.items()}
    (OUT / "modern_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["models"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "summary"])
    a = ap.parse_args()
    {"score": cmd_score, "summary": cmd_summary}[a.cmd]()
