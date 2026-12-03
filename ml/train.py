"""B0 / B1 / B3′ 학습. 검증 세트(CRF 18)로 early stopping과 temperature를 정하고, 체크포인트와 학습 기록을 남긴다.

    uv run python -m ml.train --model B1 --seeds 0 1 2
    uv run python -m ml.train --model B3p --seeds 0 1 2      # 압축 증강
    uv run python -m ml.train --model B0 --seeds 0 1 2

결과: AITRACE_DATA/checkpoints/{model}_seed{s}.pt, reports/results/train/{model}_seed{s}.json
(테스트 세트 평가는 ml.run_experiments가 한다. 여기서는 test를 보지 않는다.)
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.common import DATA, REPO
from ml.dataset import SplitData, load_split
from ml.metrics import auroc, binary_labels, ece, f1_score
from ml.models import build

CKPT_DIR = DATA / "checkpoints"
REPORT_DIR = REPO / "reports" / "results" / "train"
CRFS = (18, 23, 28, 35)
CONFIGS = {
    "B0": {"lr": 1e-3, "wd": 1e-4, "epochs": 30, "patience": 5, "batch": 512, "crfs": [18]},
    "B1": {"lr": 3e-4, "wd": 0.01, "epochs": 40, "patience": 6, "batch": 256, "crfs": [18]},
    "B3p": {"lr": 3e-4, "wd": 0.01, "epochs": 40, "patience": 6, "batch": 256, "crfs": list(CRFS)},
    # 정규화 강화판 (models.build가 hidden 128·dropout 0.3·입력 dropout 0.2로 만든다)
    "B1r": {"lr": 3e-4, "wd": 0.05, "epochs": 40, "patience": 8, "batch": 256, "crfs": [18], "frame_drop": 0.25},
    "B3r": {"lr": 3e-4, "wd": 0.05, "epochs": 40, "patience": 8, "batch": 256, "crfs": list(CRFS), "frame_drop": 0.25},
    # 2차: 새 원본(DAVIS·휴대폰 실제, Wan 2.1 AI) 추가 + 화질 저하 버전(가상 CRF 123)까지 섞어 학습
    "B4": {"lr": 3e-4, "wd": 0.01, "epochs": 40, "patience": 6, "batch": 256, "crfs": list(CRFS) + [123]},
    # 3차: 최신 생성기(AIGVDBench)·고화질 실제(OpenVid-HD)·일반 화질 실제(GenBuster)로 만든 v3 혼합 영상만 쓴다
    "B5": {"lr": 3e-4, "wd": 0.01, "epochs": 40, "patience": 6, "batch": 256, "crfs": list(CRFS) + [123],
           "prefix": "v3_"},
    # B5에서 실전 시험 사례와 같은 장면의 원본(강아지 휴대폰 영상 2개)이 들어간 혼합 영상을 뺀 판 (학습 누수 확인)
    "B5c": {"lr": 3e-4, "wd": 0.01, "epochs": 40, "patience": 6, "batch": 256, "crfs": list(CRFS) + [123],
            "prefix": "v3_", "exclude_sources": ["real_phone_KakaoTalk_20261203_053355387", "real_phone_v_71c6f53d"]},
}


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _t(a, dev, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return t.to(dtype) if dtype is not None else t


@torch.no_grad()
def predict_logits(model, d: SplitData, dev, batch: int = 1024) -> np.ndarray:
    """구간 logit [N]. B0은 구간 확률을 logit으로 바꿔 돌려준다(temperature 보정을 같은 방식으로 하기 위해)."""
    model.eval()
    out = []
    for i in range(0, len(d.target), batch):
        x = _t(d.x[i:i + batch], dev, torch.float32)
        m, s = _t(d.mask[i:i + batch], dev), _t(d.in_seg[i:i + batch], dev)
        if model.kind == "frame":
            p = model.segment_prob(x, m, s).clamp(1e-6, 1 - 1e-6)
            out.append(torch.log(p / (1 - p)).cpu().numpy())
        else:
            out.append(model.logits(x, m, s).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def seg_metrics(logits: np.ndarray, target: np.ndarray, T: float = 1.0, thr: float = 0.5) -> dict:
    ok = ~np.isnan(logits) & ~np.isnan(target)
    p = 1 / (1 + np.exp(-logits[ok] / T))
    y = binary_labels(target[ok])
    f = f1_score(y, p >= thr)
    return {"f1": f["f1"], "auroc": auroc(y, p), "ece": ece(p, y), "n": int(ok.sum())}


def fit_temperature(logits: np.ndarray, target: np.ndarray) -> float:
    """검증 세트에서 이진 정답(비율 ≥ 0.5)에 대한 NLL을 최소화하는 T."""
    ok = ~np.isnan(logits) & ~np.isnan(target)
    z = torch.tensor(logits[ok], dtype=torch.float64)
    y = torch.tensor(binary_labels(target[ok]), dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20))


def best_threshold(logits: np.ndarray, target: np.ndarray, T: float) -> float:
    ok = ~np.isnan(logits) & ~np.isnan(target)
    p = 1 / (1 + np.exp(-logits[ok] / T))
    y = binary_labels(target[ok])
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, p >= g)["f1"] for g in grid]
    return float(grid[int(np.argmax(f1s))])


def train_one(name: str, seed: int, train_sets: list[SplitData], val: SplitData, dev: str) -> dict:
    cfg = CONFIGS[name]
    set_seed(seed)
    model = build(name).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    base = train_sets[0]
    keep = ~np.isnan(base.target) & base.mask.any(1)
    rows = np.flatnonzero(keep)
    # CRF별 특징을 GPU에 올려 두면 배치마다 CRF를 고르는 비용이 없다(4 × 0.3GB fp16).
    xs = [_t(s.x, dev) for s in train_sets]
    masks = [_t(s.mask, dev) for s in train_sets]
    in_segs = [_t(s.in_seg, dev) for s in train_sets]
    target = _t(base.target, dev)
    frame_y = _t(base.frame_y.astype(np.int64), dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    hist, best, best_state, bad = [], -1.0, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.from_numpy(rows)[torch.randperm(len(rows), generator=gen)]
        tot, nb = 0.0, 0
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]].to(dev)
            # 압축 증강: 샘플마다 CRF 버전을 무작위로 고른다 (B0·B1은 CRF 18 하나뿐)
            c = torch.randint(len(xs), (len(idx),), generator=gen).to(dev)
            x = torch.stack(xs)[c, idx].float() if len(xs) > 1 else xs[0][idx].float()
            m = torch.stack(masks)[c, idx] if len(xs) > 1 else masks[0][idx]
            s = torch.stack(in_segs)[c, idx] if len(xs) > 1 else in_segs[0][idx]
            if cfg.get("frame_drop"):
                # 프레임 무작위 가림: 유효 프레임의 일부를 빼되, 구간 안 프레임이 하나는 남게 한다
                drop = (torch.rand(m.shape, generator=gen).to(dev) < cfg["frame_drop"]) & m
                m2 = m & ~drop
                m = torch.where((m2 & s).any(1, keepdim=True), m2, m)
            if model.kind == "frame":
                fy = frame_y[idx]
                use = m & (fy >= 0)
                logit = model.frame_logits(x)[use]
                loss = F.binary_cross_entropy_with_logits(logit, fy[use].float())
            else:
                z = model.logits(x, m, s)
                ok = ~torch.isnan(z)
                loss = F.binary_cross_entropy_with_logits(z[ok], target[idx][ok])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        vl = predict_logits(model, val, dev)
        vm = seg_metrics(vl, val.target)
        hist.append({"epoch": ep + 1, "train_loss": tot / max(1, nb), "val_f1": vm["f1"], "val_auroc": vm["auroc"]})
        print(f"[{name} s{seed}] ep{ep + 1:02d} loss {tot / max(1, nb):.4f} val F1 {vm['f1']:.4f} AUROC {vm['auroc']:.4f}",
              flush=True)
        if vm["f1"] > best + 1e-4:
            best, bad = vm["f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    vl = predict_logits(model, val, dev)
    T = fit_temperature(vl, val.target)
    thr = best_threshold(vl, val.target, T)
    return {"model": model, "history": hist, "temperature": T, "val_best_threshold": thr,
            "val_before_T": seg_metrics(vl, val.target, 1.0),
            "val_after_T": seg_metrics(vl, val.target, T),
            "val_after_T_at_best_thr": seg_metrics(vl, val.target, T, thr),
            "val_after_T_at_0.8": seg_metrics(vl, val.target, T, 0.8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="빠른 시험용: train 영상 수 제한")
    args = ap.parse_args()

    cfg = CONFIGS[args.model]
    t0 = time.time()
    ids = None
    if cfg.get("prefix"):
        from data.common import MANIFEST, read_jsonl
        bad = set(cfg.get("exclude_sources", []))
        ids = {r["video_id"] for r in read_jsonl(MANIFEST) if r["video_id"].startswith(cfg["prefix"])
               and not any(p["id"] in bad for p in r["sources"])}
    train_sets = [load_split("train", c, ids) for c in cfg["crfs"]]
    if args.limit:
        keep = {v["video_id"] for v in train_sets[0].videos[:args.limit]}
        train_sets = [load_split("train", c, keep) for c in cfg["crfs"]]
    # CRF 버전들이 같은 영상·같은 순서인지 확인(한 버전만 캐시된 영상은 빼고 다시 로드)
    common = set.intersection(*[set(s.video_slices) for s in train_sets])
    if any(set(s.video_slices) != common for s in train_sets):
        train_sets = [load_split("train", c, common) for c in cfg["crfs"]]
    val = load_split("val", 18, ids)
    print(f"[{args.model}] train 영상 {len(train_sets[0].videos)} (창 {len(train_sets[0].target)}) × CRF {cfg['crfs']}, "
          f"val 영상 {len(val.videos)} (누락 train {len(train_sets[0].missing)}, val {len(val.missing)}), "
          f"로드 {time.time() - t0:.0f}s", flush=True)

    from tools.gpu_lock import gpu_lock
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with gpu_lock(f"ml:train {args.model}") if args.device == "cuda" else _null():
        for seed in args.seeds:
            r = train_one(args.model, seed, train_sets, val, args.device)
            torch.save({"model_name": args.model, "state_dict": r["model"].state_dict(), "temperature": r["temperature"],
                        "val_best_threshold": r["val_best_threshold"], "seed": seed, "config": cfg},
                       CKPT_DIR / f"{args.model}_seed{seed}.pt")
            rep = {k: v for k, v in r.items() if k != "model"}
            rep.update({"model": args.model, "seed": seed, "config": cfg,
                        "n_train_videos": len(train_sets[0].videos), "n_val_videos": len(val.videos)})
            (REPORT_DIR / f"{args.model}_seed{seed}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                                                     encoding="utf-8")
            print(f"[{args.model} s{seed}] 완료: T={r['temperature']:.3f}, val F1(T,0.5)={r['val_after_T']['f1']:.4f}, "
                  f"ECE {r['val_before_T']['ece']:.4f}→{r['val_after_T']['ece']:.4f}", flush=True)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
