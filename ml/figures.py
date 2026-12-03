"""발표용 그림 (T19) → reports/results/figures/slides/*.png (1600×900 비율, 200dpi)

입력은 스크립트가 만든 결과 파일만 쓴다(reports/results/*.json, 특징 캐시, 체크포인트). GPU 없이 돈다.

    uv run python -m ml.figures
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from data.common import REPO  # noqa: E402

OUT = REPO / "reports" / "results" / "figures" / "slides"
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"B0": "#9aa1ab", "B1": "#2f6fda", "B3p": "#d9413f", "B1r": "#7fb0f0", "B3r": "#f0a19f",
     "real": "#2f9e5f", "ai": "#d9413f", "ink": "#1f2733"}
NAME = {"B0": "B0 프레임", "B1": "B1 시간", "B3p": "B3′ 시간+압축증강", "B1r": "B1r", "B3r": "B3r"}


def load(n):
    return json.loads((REPO / "reports" / "results" / n).read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", name)


def ms(D, m, c, key, mode="val_thr"):
    v = [D["runs"][f"{m}|{s}|{c}"][mode][key] for s in (0, 1, 2)]
    return float(np.mean(v)), float(np.std(v))


def pipeline():
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.axis("off")
    steps = [("원본 수집", "AI: GenVideo 검증세트\n10개 생성기 (zip 부분 추출)\n실제: Kinetics-400 val"),
             ("정규화 (실제·AI 동일)", "8fps · 16:9 → 가운데 2/3\n(워터마크 제거) · 320×180\nH.264 CRF 18"),
             ("검수", "전수 육안 검사\n글자·합성·검은 띠 28개 제외\n원본 단위 split"),
             ("혼합 레시피", "1,000개 (일반·C1~C4)\n편집 리듬 맞춤\n프레임 단위 정답"),
             ("특징 캐시", "CRF 18/23/28/35 렌더\n4fps → CLIP ViT-B/16\n4,000개 · 38.8분")]
    w, gap = 0.18, 0.025
    for i, (t, d) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.22), w, 0.56, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    fc="#eef3fb" if i % 2 == 0 else "#f6f7f9", ec="#c5cfdc", lw=1.2))
        ax.text(x + w / 2, 0.68, t, ha="center", va="center", fontsize=13, weight="bold", color=C["ink"])
        ax.text(x + w / 2, 0.45, d, ha="center", va="center", fontsize=10.5, color="#3b4452", linespacing=1.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.003, 0.5), xytext=(x + w + 0.003, 0.5),
                        arrowprops=dict(arrowstyle="-|>", color="#7a8494", lw=1.5))
    ax.set_xlim(-0.01, len(steps) * (w + gap))
    ax.set_ylim(0.15, 0.85)
    ax.set_title("데이터 구축 파이프라인 — 지름길(fps·해상도·워터마크·편집 리듬)을 막는 데 초점", fontsize=14, color=C["ink"], pad=6)
    save(fig, "01_data_pipeline.png")


def e1_bars(D):
    models = ["B0", "B1", "B3p"]
    keys = [("accuracy", "정확도"), ("segment_f1", "F1"), ("temporal_iou", "구간 겹침 tIoU")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(len(keys))
    bw = 0.26
    for i, m in enumerate(models):
        vals = [ms(D, m, 18, k) for k, _ in keys]
        b = ax.bar(xs + (i - 1) * bw, [v[0] for v in vals], bw, yerr=[v[1] for v in vals], capsize=3,
                   color=C[m], label=NAME[m])
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v[0] + 0.012, f"{v[0]:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(xs, [k[1] for k in keys])
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("값 (seed 3개 평균)")
    mae = {m: ms(D, m, 18, "boundary_mae_s")[0] for m in models}
    ax.set_title(f"E1 · 시간 모델 효과 (테스트, CRF 18)   경계 오차: B0 {mae['B0']:.2f}초 → B1 {mae['B1']:.2f}초", fontsize=13)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    save(fig, "02_e1_temporal.png")


def e3_lines(D):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    crfs = [18, 23, 28, 35]
    for m in ("B0", "B1", "B3p"):
        mu = [ms(D, m, c, "accuracy")[0] * 100 for c in crfs]
        sd = [ms(D, m, c, "accuracy")[1] * 100 for c in crfs]
        ax.errorbar(crfs, mu, yerr=sd, marker="o", capsize=3, lw=2.2, color=C[m], label=NAME[m])
        ax.text(35.4, mu[-1], f"{mu[-1]:.1f}%", va="center", fontsize=10, color=C[m])
    ax.set_xticks(crfs, ["18\n(원본)", "23", "28", "35\n(강한 압축)"])
    ax.set_ylabel("정확도 (%)")
    ax.set_title("E3 · 압축 강건성 — 압축 증강(B3′)이 하락을 절반 이하로", fontsize=13)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.3)
    save(fig, "03_e3_compression.png")


def confusion(D):
    r = D["runs"]["B3p|0|18"]["val_thr"]
    m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}\n({m[i, j] / m[i].sum() * 100:.1f}%)", ha="center", va="center",
                    fontsize=13, color="white" if i == j else C["ink"])
    ax.set_xticks([0, 1], ["실제로 판정", "AI로 판정"])
    ax.set_yticks([0, 1], ["정답 실제", "정답 AI"])
    ax.spines[:].set_visible(False)
    ax.set_title(f"B3′ 혼동행렬 (1초 구간 {m.sum():,}개)\n정확도 {r['accuracy'] * 100:.1f}%", fontsize=12.5)
    save(fig, "04_confusion_b3p.png")


def shortcuts(X):
    c = X["controls"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    n = c["near_vs_far_cut"]
    vals = [n["real_fpr"]["near"]["rate"], n["real_fpr"]["far"]["rate"], n["C1_real_fpr"]["near"]["rate"], n["C1_real_fpr"]["far"]["rate"]]
    b = ax.bar(range(4), np.array(vals) * 100, color=["#7a8494", "#c5cfdc", "#7a8494", "#c5cfdc"])
    ax.set_xticks(range(4), ["전체\n컷 ±1초", "전체\n컷 밖", "C1\n컷 ±1초", "C1\n컷 밖"])
    ax.text(2.5, max(vals) * 100 * 0.8, "C1 = 실제 영상끼리만\n이어 붙인 대조군", ha="center", fontsize=10, color="#5b6472")
    for r_, v in zip(b, vals):
        ax.text(r_.get_x() + r_.get_width() / 2, v * 100 + 0.3, f"{v * 100:.1f}%", ha="center", fontsize=10)
    ax.set_ylabel("실제 구간 오탐률 (%)")
    ax.set_title("장면 전환은 단서가 아니다", fontsize=12.5)
    ax = axes[1]
    g = {k: v for k, v in c["genre_fpr"].items() if v["real_fpr"]["n"] >= 30}
    names = list(g)
    fpr = [g[k]["real_fpr"]["rate"] * 100 for k in names]
    rec = [g[k]["ai_recall"]["rate"] * 100 for k in names]
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, fpr, 0.4, color=C["real"], label="실제 영상 오탐률")
    ax.bar(xs + 0.2, rec, 0.4, color=C["ai"], label="AI 영상 검출률")
    for x, v in zip(xs, fpr):
        ax.text(x - 0.2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10)
    for x, v in zip(xs, rec):
        ax.text(x + 0.2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10)
    ko = {"animal": "동물", "people": "사람", "object": "사물", "other": "기타", "city": "도시", "landscape": "풍경"}
    ax.set_xticks(xs, [ko.get(k, k) for k in names])
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_title("하지만 내용(장르) 지름길은 있다 — 동물 실제 영상 오탐↑, 사람 AI 영상 검출↓", fontsize=12.5)
    save(fig, "05_shortcuts.png")


def e4_e5(X, E4):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    gens = list(E4["runs"])
    h = [E4["runs"][g]["heldout"]["recall"] * 100 for g in gens]
    f = [E4["runs"][g]["full_model"]["recall"] * 100 for g in gens]
    xs = np.arange(len(gens))
    ax.bar(xs - 0.2, f, 0.4, color="#c5cfdc", label="학습에 포함")
    ax.bar(xs + 0.2, h, 0.4, color=C["B3p"], label="학습에서 제외")
    for x, v in zip(xs, h):
        ax.text(x + 0.2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_xticks(xs, gens)
    ax.set_ylim(0, 112)
    ax.set_ylabel("AI 구간 검출률 (%)")
    ax.set_title("E4 · 처음 보는 생성기도 대부분 잡는다", fontsize=12.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=10)
    ax = axes[1]
    e = X["e5"]
    keys = [("frames_top1", "프레임 1개"), ("frames_top2", "프레임 2개"), ("patches_top5", "패치 5칸")]
    xs = np.arange(len(keys))
    top = [e[k]["top_drop"]["mean"] for k, _ in keys]
    rnd = [e[k]["random_drop"]["mean"] for k, _ in keys]
    ax.bar(xs - 0.2, top, 0.4, color=C["ai"], label="근거로 보여 준 곳 제거")
    ax.bar(xs + 0.2, rnd, 0.4, color="#c5cfdc", label="무작위 제거")
    for x, v in zip(xs, top):
        ax.text(x - 0.2, v + 0.05, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks(xs, [k[1] for k in keys])
    ax.set_ylabel("점수 하락 (0~100점)")
    ax.set_title("E5 · 근거는 실제 판단에 기여한다 (효과는 작음)", fontsize=12.5)
    ax.legend(frameon=False, fontsize=10)
    save(fig, "06_e4_e5.png")


def timeline_example():
    """데모 영상(test_mix_00936)의 정답 vs 예측 — 특징 캐시 + B3′ seed 0, CPU."""
    import torch
    from ml.dataset import load_split
    from ml.run_experiments import load_ckpt, video_records
    from ml.train import predict_logits
    vid = "test_mix_00936"
    d = load_split("test", 18, {vid})
    if not d.videos:
        return
    model, meta = load_ckpt("B3p", 0)
    rec = video_records(d, predict_logits(model, d, "cpu"), meta["temperature"])[0]
    fig, ax = plt.subplots(figsize=(13, 3.2))
    for a, b in rec["true"]:
        ax.axvspan(a, b, color=C["ai"], alpha=0.15, lw=0)
    mids = [(a + b) / 2 for a, b in rec["bounds"]]
    ax.plot(mids, rec["prob"] * 100, "-o", ms=3, color=C["ink"], lw=1.8, label="예측 점수")
    ax.axhline(80, color=C["ai"], ls="--", lw=1.2, label="80점 기준")
    ax.set_ylim(-3, 103)
    ax.set_xlim(0, rec["entry"]["duration_s"])
    ax.set_xlabel("시간 (초)    붉은 배경 = 정답 AI 구간")
    ax.set_ylabel("의심 점수")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    ax.set_title(f"데모 영상 {vid} ({rec['entry']['duration_s']:.1f}초) — 정답 AI 구간과 예측 점수", fontsize=13)
    save(fig, "07_demo_timeline.png")
    del torch


def main():
    D, X, E4 = load("detailed.json"), load("results.json"), load("e4_holdout.json")
    print("[figures] →", OUT)
    pipeline()
    e1_bars(D)
    e3_lines(D)
    confusion(D)
    shortcuts(X)
    e4_e5(X, E4)
    timeline_example()


if __name__ == "__main__":
    main()
