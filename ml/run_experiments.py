"""모든 실험을 한 번에 재현하고 reports/에 결과를 쓴다 (스크립트가 직접 쓴 수치만 결과로 인정).

    uv run python -m ml.run_experiments            # 전부
    uv run python -m ml.run_experiments --skip-e5  # E5(GPU 많이 씀) 빼고

E1  B0 vs B1 (CRF 18)                       — 시간 모델 효과 (R1)
E3  B1 vs B3′, 테스트 CRF 18/23/28/35       — 압축 증강 효과 (R2)
E5  상위 기여 프레임/패치 제거 vs 무작위 제거 — 근거의 충실성 (R3)
C   대조군 C1~C4·생성기별·장르별 성능       — 지름길 점검 (R0)
임계값: 각 체크포인트의 val 최적 임계값(테스트로 고르지 않음). UI 기준 80점 결과도 따로.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import numpy as np
import torch

from data.common import DATA, REPO, SOURCES_JSONL, read_jsonl
from ml.dataset import load_split
from ml.metrics import binary_labels, evaluate
from ml.models import build
from ml.train import predict_logits

CKPT_DIR = DATA / "checkpoints"
OUT = REPO / "reports" / "results"
FIG = OUT / "figures"
MODELS = ["B0", "B1", "B3p", "B1r", "B3r", "B4"]  # 체크포인트가 없는 모델은 건너뛴다
TEST_CRFS = [18, 23, 28, 35]
NAMES = {"B0": "B0 프레임 선형", "B1": "B1 시간 모델", "B3p": "B3′ 시간 모델+압축 증강",
         "B1r": "B1r 시간 모델(정규화 강화)", "B3r": "B3r 정규화 강화+압축 증강",
         "B4": "B4 2차(최신 AI·다양한 실제·화질 증강)"}


def load_ckpt(name: str, seed: int):
    p = CKPT_DIR / f"{name}_seed{seed}.pt"
    if not p.exists():
        return None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = build(ck["model_name"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


def video_records(d, logits: np.ndarray, T: float) -> list[dict]:
    prob = 1 / (1 + np.exp(-logits / T))
    out = []
    for v in d.videos:
        a, b = d.video_slices[v["video_id"]]
        out.append({"video_id": v["video_id"], "ratio": d.target[a:b], "prob": prob[a:b], "bounds": v["bounds"],
                    "true": v["true"], "control": v["control"], "entry": v["entry"]})
    return out


def mean_std(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


# ───────────────────────── 대조군·세부 분석
def _cut_times(entry) -> list[float]:
    ps = sorted(entry["sources"], key=lambda p: p["start_s"])
    return [p["start_s"] for p in ps[1:]]


def control_analysis(recs: list[dict], thr: float, src_by_id: dict) -> dict:
    """구간 단위로 쪼개서: 대조군별 오탐률/검출률, 컷 근처(±1초) vs 먼 곳, 생성기별 검출률, 장르별 오탐률."""
    rows = []
    for v in recs:
        cuts = _cut_times(v["entry"])
        for k, (a, b) in enumerate(v["bounds"]):
            p, r = v["prob"][k], v["ratio"][k]
            if math.isnan(p) or math.isnan(r):
                continue
            mid = (a + b) / 2
            near = any(abs(mid - c) <= 1.0 for c in cuts)
            # 구간을 가장 많이 덮는 원본
            best, cov = None, 0.0
            for s in v["entry"]["sources"]:
                o = max(0.0, min(b, s["end_s"]) - max(a, s["start_s"]))
                if o > cov:
                    best, cov = s["id"], o
            src = src_by_id.get(best, {})
            rows.append({"control": v["control"] or "mix", "y": int(r >= 0.5), "pred": int(p >= thr), "prob": float(p),
                         "near_cut": near, "generator": src.get("generator_id"), "genre": src.get("genre")})

    def rate(sel, key="pred"):
        sel = list(sel)
        return {"rate": float(np.mean([s[key] for s in sel])) if sel else float("nan"), "n": len(sel)}

    out = {"by_control": {}, "near_vs_far_cut": {}, "generator_recall": {}, "genre_fpr": {}}
    for c in ("mix", "C4_genre_matched", "C1_real_real", "C2_ai_ai", "C3_unedited"):
        sel = [r for r in rows if r["control"] == c]
        out["by_control"][c] = {"fpr_real": rate(r for r in sel if r["y"] == 0),
                                "recall_ai": rate(r for r in sel if r["y"] == 1),
                                "mean_prob_real": rate((r for r in sel if r["y"] == 0), "prob"),
                                "mean_prob_ai": rate((r for r in sel if r["y"] == 1), "prob")}
    for lab, name in ((0, "real_fpr"), (1, "ai_recall")):
        out["near_vs_far_cut"][name] = {"near": rate(r for r in rows if r["y"] == lab and r["near_cut"]),
                                        "far": rate(r for r in rows if r["y"] == lab and not r["near_cut"])}
    # C1 전용: 실제+실제 영상의 컷 근처 오탐(장면 전환 지름길의 직접 증거)
    out["near_vs_far_cut"]["C1_real_fpr"] = {
        "near": rate(r for r in rows if r["control"] == "C1_real_real" and r["near_cut"]),
        "far": rate(r for r in rows if r["control"] == "C1_real_real" and not r["near_cut"])}
    for g in sorted({r["generator"] for r in rows if r["generator"]}):
        out["generator_recall"][g] = rate(r for r in rows if r["y"] == 1 and r["generator"] == g)
    for g in sorted({r["genre"] for r in rows if r["genre"]}):
        out["genre_fpr"][g] = {"real_fpr": rate(r for r in rows if r["y"] == 0 and r["genre"] == g),
                               "ai_recall": rate(r for r in rows if r["y"] == 1 and r["genre"] == g)}
    return out


# ───────────────────────── E5 충실성
@torch.no_grad()
def e5_faithfulness(model, T, d, dev, n_patch: int = 60, seed: int = 0) -> dict:
    from ml.explain import GRID, score_fn
    score = score_fn(model.to(dev), T)
    rng = random.Random(seed)
    x_all = torch.from_numpy(d.x).float()
    m_all, s_all = torch.from_numpy(d.mask), torch.from_numpy(d.in_seg)
    base = score(x_all.to(dev), m_all.to(dev), s_all.to(dev)).cpu().numpy()
    cand = [i for i in np.flatnonzero(base >= 60) if m_all[i].sum() >= 3]
    res = {"n_segments": len(cand)}
    for k in (1, 2):
        top_d, rnd_d = [], []
        for i in cand:
            x, m, s = x_all[i].to(dev), m_all[i].to(dev), s_all[i].to(dev)
            valid = torch.nonzero(m).flatten().tolist()
            # 각 프레임을 하나씩 뺀 점수로 기여 순위를 매긴 뒤, 상위 k개를 "함께" 뺀다
            ms = m[None].repeat(len(valid), 1)
            for r, j in enumerate(valid):
                ms[r, j] = False
            single = score(x[None].expand(len(valid), -1, -1), ms, s[None].expand(len(valid), -1)).cpu().numpy()
            order = [valid[j] for j in np.argsort(single)]  # 뺐을 때 점수가 가장 낮아지는 순
            mt = m.clone()
            mt[order[:k]] = False
            mr = m.clone()
            mr[rng.sample(valid, k)] = False
            top_d.append(base[i] - float(score(x[None], mt[None], s[None])[0]))
            rnd_d.append(base[i] - float(score(x[None], mr[None], s[None])[0]))
        res[f"frames_top{k}"] = {"top_drop": mean_std(top_d), "random_drop": mean_std(rnd_d)}

    # 패치: 상위 기여 프레임 하나에서 히트맵 상위 5칸을 함께 가림 vs 무작위 5칸 (CLIP 재계산이 필요해 표본 n_patch개)
    from data.render import render_mix
    from ml.features import FrameEncoder
    from ml.preprocess import CLIP_MEAN, sample_frames, to_clip_tensor
    import tempfile
    from pathlib import Path
    enc = FrameEncoder()
    gray = (CLIP_MEAN * 255).astype(np.uint8)
    row_owner = {}
    for v in d.videos:
        a, b = d.video_slices[v["video_id"]]
        for r in range(a, b):
            row_owner[r] = (v, r - a)
    picks = rng.sample(cand, min(n_patch, len(cand)))
    top5, rnd5, frame_cache = [], [], {}
    with tempfile.TemporaryDirectory() as td:
        for i in picks:
            v, k = row_owner[i]
            if v["video_id"] not in frame_cache:
                p = render_mix(v["entry"], d.crf if d.crf != 18 else None, Path(td) / "v.mp4")
                frame_cache.clear()
                frame_cache[v["video_id"]] = sample_frames(p)[1]
            frames = frame_cache[v["video_id"]]
            x, m, s = x_all[i].to(dev), m_all[i].to(dev), s_all[i].to(dev)
            valid = torch.nonzero(m).flatten().tolist()
            ms = m[None].repeat(len(valid), 1)
            for r, j in enumerate(valid):
                ms[r, j] = False
            single = score(x[None].expand(len(valid), -1, -1), ms, s[None].expand(len(valid), -1)).cpu().numpy()
            j = valid[int(np.argmin(single))]
            t_row = int(round((v["bounds"][k][0] + (j - 2) / 4) * 4))
            img = frames[t_row]
            h, w, _ = img.shape
            cells = [(gy, gx) for gy in range(GRID) for gx in range(GRID)]

            def occlude(cs):
                im = img.copy()
                for gy, gx in cs:
                    im[gy * h // GRID:(gy + 1) * h // GRID, gx * w // GRID:(gx + 1) * w // GRID] = gray
                return im
            singles = np.stack([occlude([c]) for c in cells])
            f1 = torch.from_numpy(enc.encode(to_clip_tensor(singles), batch_size=49).astype(np.float32)).to(dev)
            xs = x[None].repeat(len(cells), 1, 1)
            xs[:, j] = f1
            sc = score(xs, m[None].expand(len(cells), -1), s[None].expand(len(cells), -1)).cpu().numpy()
            top = [cells[c] for c in np.argsort(sc)[:5]]
            rnd = rng.sample(cells, 5)
            both = torch.from_numpy(enc.encode(to_clip_tensor(np.stack([occlude(top), occlude(rnd)]))).astype(np.float32)).to(dev)
            for feat, sink in ((both[0], top5), (both[1], rnd5)):
                xx = x.clone()
                xx[j] = feat
                sink.append(base[i] - float(score(xx[None], m[None], s[None])[0]))
    res["patches_top5"] = {"top_drop": mean_std(top5), "random_drop": mean_std(rnd5), "n": len(picks)}
    return res


# ───────────────────────── 보고서
def fmt(ms, digits=3):
    if ms is None or ms.get("n", 0) == 0 or math.isnan(ms["mean"]):
        return "—"
    return f"{ms['mean']:.{digits}f} ± {ms['std']:.{digits}f}" if ms["n"] > 1 else f"{ms['mean']:.{digits}f}"


def write_report(R: dict):
    L = ["# 실험 결과", "", f"`uv run python -m ml.run_experiments`가 {R['created']}에 생성. 손으로 고치지 않는다.",
         f"테스트: 혼합 영상 {R['n_test_videos']}개. 값은 seed {R['seeds']}의 평균 ± 표준편차. "
         "임계값은 각 모델의 검증 세트 최적값(테스트로 고르지 않음).", ""]
    keys = [("segment_f1", "Segment F1"), ("segment_auroc", "AUROC"), ("temporal_iou", "tIoU"),
            ("boundary_mae_s", "경계 MAE(초)"), ("ece", "ECE")]
    L += ["## E1 · 시간 모델 효과 (CRF 18)", "", "| 모델 | " + " | ".join(k[1] for k in keys) + " |",
          "|---|" + "---|" * len(keys)]
    for m in MODELS:
        if m in R["agg"]:
            a = R["agg"][m]["18"]["val_thr"]
            L.append(f"| {NAMES[m]} | " + " | ".join(fmt(a.get(k)) for k, _ in keys) + " |")
    L += ["", "UI 기준(80점)에서의 Segment F1: " + ", ".join(
        f"{NAMES[m]} {fmt(R['agg'][m]['18']['ui80'].get('segment_f1'))}" for m in MODELS if m in R["agg"]), ""]
    L += ["## E3 · 압축 강건성 (Segment F1 / AUROC)", "", "| 모델 | " + " | ".join(f"CRF {c}" for c in TEST_CRFS) +
          " | F1 하락(18→35) |", "|---|" + "---|" * (len(TEST_CRFS) + 1)]
    for m in MODELS:
        if m not in R["agg"]:
            continue
        cells = [f"{fmt(R['agg'][m][str(c)]['val_thr'].get('segment_f1'))} / "
                 f"{fmt(R['agg'][m][str(c)]['val_thr'].get('segment_auroc'))}" for c in TEST_CRFS]
        L.append(f"| {NAMES[m]} | " + " | ".join(cells) + f" | {fmt(R['agg'][m]['f1_drop_18_35'])} |")
    if "e5" in R:
        e = R["e5"]
        L += ["", f"## E5 · 근거의 충실성 ({R['e5_model']}, 점수 ≥ 60인 구간 {e['n_segments']}개)", "",
              "| 제거 대상 | 상위 기여 제거 시 점수 하락 | 무작위 제거 시 점수 하락 |", "|---|---|---|"]
        for k in ("frames_top1", "frames_top2"):
            L.append(f"| 프레임 {k[-1]}개 | {fmt(e[k]['top_drop'], 2)} | {fmt(e[k]['random_drop'], 2)} |")
        L.append(f"| 패치 5칸 (표본 {e['patches_top5']['n']}구간) | {fmt(e['patches_top5']['top_drop'], 2)} | "
                 f"{fmt(e['patches_top5']['random_drop'], 2)} |")
    c = R.get("controls")
    if c:
        L += ["", f"## 지름길 점검 ({R['controls_model']}, CRF 18, val 임계값)", "",
              "| 영상 종류 | 실제 구간 오탐률 | AI 구간 검출률 |", "|---|---|---|"]
        lab = {"mix": "일반 혼합", "C4_genre_matched": "C4 같은 장르 혼합", "C1_real_real": "C1 실제+실제",
               "C2_ai_ai": "C2 AI+AI", "C3_unedited": "C3 무편집"}
        for k, v in c["by_control"].items():
            L.append(f"| {lab[k]} | {v['fpr_real']['rate']:.3f} (n={v['fpr_real']['n']}) | "
                     f"{v['recall_ai']['rate']:.3f} (n={v['recall_ai']['n']}) |")
        n = c["near_vs_far_cut"]
        L += ["", "컷(조각 경계) ±1초 안 vs 밖:",
              f"- 실제 구간 오탐률: 컷 근처 {n['real_fpr']['near']['rate']:.3f} (n={n['real_fpr']['near']['n']}) / "
              f"먼 곳 {n['real_fpr']['far']['rate']:.3f} (n={n['real_fpr']['far']['n']})",
              f"- C1(실제+실제)만: 컷 근처 {n['C1_real_fpr']['near']['rate']:.3f} / 먼 곳 {n['C1_real_fpr']['far']['rate']:.3f}",
              f"- AI 구간 검출률: 컷 근처 {n['ai_recall']['near']['rate']:.3f} / 먼 곳 {n['ai_recall']['far']['rate']:.3f}", "",
              "생성기별 AI 구간 검출률: " + ", ".join(f"{g} {v['rate']:.2f}" for g, v in c["generator_recall"].items()), "",
              "장르별 (실제 오탐률 / AI 검출률): " + ", ".join(
                  f"{g} {v['real_fpr']['rate']:.2f}/{v['ai_recall']['rate']:.2f}" for g, v in c["genre_fpr"].items()), ""]
    L += ["## 그림", "", "- `figures/e3_crf_f1.png` — CRF별 Segment F1", "- `figures/e5_faithfulness.png` — E5 막대", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def figures(R: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    for m, col in zip(MODELS, ["#888888", "#2f6fda", "#d9413f", "#2f9e5f", "#9b59b6", "#e0a030"]):
        if m not in R["agg"]:
            continue
        mu = [R["agg"][m][str(c)]["val_thr"]["segment_f1"]["mean"] for c in TEST_CRFS]
        sd = [R["agg"][m][str(c)]["val_thr"]["segment_f1"]["std"] for c in TEST_CRFS]
        ax.errorbar(TEST_CRFS, mu, yerr=sd, marker="o", capsize=3, label=NAMES[m], color=col)
    ax.set_xlabel("테스트 압축 강도 (CRF, 클수록 강함)")
    ax.set_ylabel("Segment F1")
    ax.set_xticks(TEST_CRFS)
    ax.grid(alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "e3_crf_f1.png")
    plt.close(fig)
    if "e5" in R:
        e = R["e5"]
        labels = ["프레임 1개", "프레임 2개", "패치 5칸"]
        keys = ["frames_top1", "frames_top2", "patches_top5"]
        top = [e[k]["top_drop"]["mean"] for k in keys]
        rnd = [e[k]["random_drop"]["mean"] for k in keys]
        xs = np.arange(len(keys))
        fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
        ax.bar(xs - 0.18, top, 0.36, label="상위 기여 제거", color="#d9413f")
        ax.bar(xs + 0.18, rnd, 0.36, label="무작위 제거", color="#8d95a3")
        ax.set_xticks(xs, labels)
        ax.set_ylabel("점수 하락 (0~100)")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.3)
        fig.tight_layout()
        fig.savefig(FIG / "e5_faithfulness.png")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-e5", action="store_true")
    ap.add_argument("--e5-model", default="B3p")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from tools.gpu_lock import gpu_lock
    t0 = time.time()
    tests = {c: load_split("test", c) for c in TEST_CRFS}
    src_by_id = {s["source_id"]: s for s in read_jsonl(SOURCES_JSONL)}
    R = {"created": time.strftime("%Y-%m-%d %H:%M"), "seeds": args.seeds, "n_test_videos": len(tests[18].videos),
         "missing_cache": {c: len(d.missing) for c, d in tests.items()}, "runs": {}, "agg": {}}
    with gpu_lock("ml:run_experiments"):
        for m in MODELS:
            for seed in args.seeds:
                ck = load_ckpt(m, seed)
                if ck is None:
                    print(f"[exp] 체크포인트 없음: {m} seed {seed}", flush=True)
                    continue
                model, meta = ck
                model.to(args.device)
                T, thr = meta["temperature"], meta["val_best_threshold"]
                for c, d in tests.items():
                    recs = video_records(d, predict_logits(model, d, args.device), T)
                    R["runs"][f"{m}|{seed}|{c}"] = {"val_thr": evaluate(recs, thr), "ui80": evaluate(recs, 0.8),
                                                    "threshold": thr, "temperature": T}
                    if c == 18 and seed == args.seeds[0] and m == args.e5_model:
                        R["controls"] = control_analysis(recs, thr, src_by_id)
                        R["controls_model"] = f"{m} seed {seed}"
                print(f"[exp] {m} seed {seed} 평가 완료 ({time.time() - t0:.0f}s)", flush=True)
        for m in MODELS:
            runs = {k: v for k, v in R["runs"].items() if k.startswith(m + "|")}
            if not runs:
                continue
            R["agg"][m] = {}
            for c in TEST_CRFS:
                R["agg"][m][str(c)] = {}
                for mode in ("val_thr", "ui80"):
                    vals = [v[mode] for k, v in runs.items() if k.endswith(f"|{c}")]
                    R["agg"][m][str(c)][mode] = {key: mean_std([x[key] for x in vals]) for key in vals[0]
                                                 if isinstance(vals[0][key], (int, float))}
            drops = [runs[f"{m}|{s}|18"]["val_thr"]["segment_f1"] - runs[f"{m}|{s}|35"]["val_thr"]["segment_f1"]
                     for s in args.seeds if f"{m}|{s}|18" in runs and f"{m}|{s}|35" in runs]
            R["agg"][m]["f1_drop_18_35"] = mean_std(drops)
        if not args.skip_e5 and (CKPT_DIR / f"{args.e5_model}_seed{args.seeds[0]}.pt").exists():
            model, meta = load_ckpt(args.e5_model, args.seeds[0])
            R["e5"] = e5_faithfulness(model, meta["temperature"], tests[18], args.device)
            R["e5_model"] = f"{args.e5_model} seed {args.seeds[0]}"
            print(f"[exp] E5 완료 ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    write_report(R)
    figures(R)
    print(f"[exp] 끝 → reports/results/RESULTS.md ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
