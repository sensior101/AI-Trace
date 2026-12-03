"""E2 · CLIP LoRA 미세조정 (B2 = LoRA + 시간 모델, B3 = B2 + 압축 증강).

- CLIP ViT-B/16 비전 인코더의 attention Q·V projection에 LoRA(rank 8, alpha 16, dropout 0.05)를 붙인다. 나머지는 고정.
- 시간 모델(헤드)은 이미 학습된 B1(B2용)·B3′(B3용) 체크포인트에서 시작해 LoRA와 함께 미세조정한다.
  LoRA의 B 행렬은 0으로 초기화되므로 학습 시작 시점의 모델은 B1/B3′와 정확히 같다 → 차이는 LoRA 학습 효과다.
- 특징 캐시를 쓸 수 없으므로 매 에폭 영상을 CPU 작업자들이 렌더·디코딩하고, 영상마다 무작위 창 K개만 골라 학습한다.
- 검증: 매 에폭 val(CRF 18) 전체 특징을 LoRA 인코더로 다시 뽑아 F1로 early stopping.
- 끝나면 val·test 특징(CRF 18/23/28/35)을 LoRA 인코더로 뽑아 features/lora_{모델}_seed{s}/에 캐시하고 평가한다.

    uv run python -m ml.lora --model B2 --seed 0
    uv run python -m ml.lora --model B3 --seed 0
결과: AITRACE_DATA/checkpoints/{모델}_seed{s}.pt (LoRA 가중치 + 헤드), reports/results/train/{모델}_seed{s}.json, reports/results/e2_{모델}_seed{s}.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.common import DATA, MANIFEST, REPO, read_jsonl
from ml.cache_features import CRFS, _work, cache_path
from ml.dataset import load_split
from ml.features import MODEL_NAME
from ml.metrics import evaluate
from ml.models import build
from ml.preprocess import to_clip_tensor
from ml.run_experiments import video_records
from ml.train import best_threshold, fit_temperature, predict_logits, seg_metrics, set_seed
from ml.windows import build_windows

CKPT = DATA / "checkpoints"
BASE = {"B2": "B1", "B3": "B3p"}
CFG = {"epochs": 8, "patience": 2, "windows_per_video": 8, "videos_per_step": 2,
       "lr_lora": 1e-4, "lr_head": 5e-5, "wd": 0.01, "r": 8, "alpha": 16, "lora_dropout": 0.05}


def build_encoder(dev):
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPVisionModel
    base = CLIPVisionModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=CFG["r"], lora_alpha=CFG["alpha"], lora_dropout=CFG["lora_dropout"],
                     target_modules=["q_proj", "v_proj"], bias="none")
    return get_peft_model(base, cfg).to(dev)


def encode(enc, frames: np.ndarray, dev, grad: bool, batch: int = 64) -> torch.Tensor:
    x = to_clip_tensor(frames)
    outs = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), batch):
            outs.append(enc(pixel_values=x[i:i + batch].to(dev)).pooler_output.float())
    return torch.cat(outs)


def extract(enc, rows, crfs, out_dir, dev, workers, label):
    """rows × crfs 영상을 LoRA 인코더로 특징 추출해 npz로 저장(이미 있으면 건너뜀)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(r, c) for c in crfs for r in rows if not cache_path(r["video_id"], c, out_dir).exists()]
    enc.eval()
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for n, (vid, crf, times, frames, valid, err) in enumerate(pool.imap_unordered(_work, jobs, chunksize=1), 1):
            if err:
                print(f"[lora] 추출 실패 {vid} crf{crf}: {err}", flush=True)
                continue
            feats = encode(enc, frames, dev, grad=False).cpu().numpy().astype(np.float16)
            np.savez(cache_path(vid, crf, out_dir), times=times, feats=feats, valid=valid)
            if n % 100 == 0:
                print(f"[lora] {label} 특징 {n}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(BASE))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="빠른 시험: train 영상 수")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    args = ap.parse_args()
    from tools.gpu_lock import gpu_lock

    dev = "cuda"
    name, seed = args.model, args.seed
    set_seed(seed)
    rng = random.Random(seed)
    tag = f"{name}_seed{seed}"
    feat_dir = DATA / "features" / f"lora_{tag}"
    man = read_jsonl(MANIFEST)
    train_rows = [r for r in man if r["split"] == "train"][: args.limit]
    val_rows = [r for r in man if r["split"] == "val"]
    test_rows = [r for r in man if r["split"] == "test"]
    train_crfs = [18] if name == "B2" else list(CRFS)

    base = torch.load(CKPT / f"{BASE[name]}_seed{seed}.pt", map_location="cpu", weights_only=False)
    head = build(base["model_name"])
    head.load_state_dict(base["state_dict"])

    t_start = time.time()
    with gpu_lock(f"ml:lora {tag}"):
        enc = build_encoder(dev)
        head.to(dev)
        n_lora = sum(p.numel() for p in enc.parameters() if p.requires_grad)
        print(f"[lora] {tag}: LoRA 학습 파라미터 {n_lora:,} / CLIP 전체 {sum(p.numel() for p in enc.parameters()):,}, "
              f"헤드 {sum(p.numel() for p in head.parameters()):,} (출발점 {BASE[name]} seed {seed})", flush=True)
        opt = torch.optim.AdamW([{"params": [p for p in enc.parameters() if p.requires_grad], "lr": CFG["lr_lora"]},
                                 {"params": head.parameters(), "lr": CFG["lr_head"]}], weight_decay=CFG["wd"])
        hist, best, best_state, bad = [], -1.0, None, 0

        def val_f1(epoch):
            vdir = feat_dir / f"_val_ep{epoch}"
            extract(enc, val_rows, [18], vdir, dev, args.workers, "val")
            v = load_split("val", 18, feat_dir=vdir)
            lg = predict_logits(head, v, dev)
            for f in vdir.glob("*.npz"):
                f.unlink()
            vdir.rmdir()
            return v, lg

        v, lg = val_f1(0)
        m0 = seg_metrics(lg, v.target)
        print(f"[lora] 시작점 val F1 {m0['f1']:.4f} AUROC {m0['auroc']:.4f}", flush=True)
        hist.append({"epoch": 0, "val_f1": m0["f1"], "val_auroc": m0["auroc"]})
        best = m0["f1"]
        best_state = ({k: v_.detach().cpu().clone() for k, v_ in enc.state_dict().items() if "lora_" in k},
                      {k: v_.detach().cpu().clone() for k, v_ in head.state_dict().items()})

        for ep in range(1, args.epochs + 1):
            enc.train()
            head.train()
            order = train_rows[:]
            rng.shuffle(order)
            jobs = [(r, rng.choice(train_crfs)) for r in order]
            t0, tot, nb, nv = time.time(), 0.0, 0, 0
            opt.zero_grad()
            with mp.get_context("spawn").Pool(args.workers) as pool:
                for vid, crf, times, frames, valid, err in pool.imap_unordered(_work, jobs, chunksize=1):
                    if err:
                        continue
                    entry = next(r for r in order if r["video_id"] == vid)
                    w = build_windows(vid, entry["duration_s"], times, valid, entry)
                    ok = np.flatnonzero(~np.isnan(w.target) & w.mask.any(1))
                    if not len(ok):
                        continue
                    sel = np.array(rng.sample(list(ok), min(CFG["windows_per_video"], len(ok))))
                    rows_needed = np.unique(w.idx[sel][w.mask[sel]])
                    feats = encode(enc, frames[rows_needed], dev, grad=True)
                    remap = {r: i for i, r in enumerate(rows_needed)}
                    idx = np.vectorize(lambda r: remap.get(r, 0))(w.idx[sel])
                    x = feats[torch.from_numpy(idx).to(dev)]
                    m = torch.from_numpy(w.mask[sel]).to(dev)
                    s = torch.from_numpy(w.in_seg[sel]).to(dev)
                    z = head.logits(x, m, s)
                    keep = ~torch.isnan(z)
                    loss = F.binary_cross_entropy_with_logits(z[keep], torch.from_numpy(w.target[sel]).to(dev)[keep])
                    (loss / CFG["videos_per_step"]).backward()
                    nv += 1
                    tot += float(loss.detach())
                    if nv % CFG["videos_per_step"] == 0:
                        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                        opt.step()
                        opt.zero_grad()
                        nb += 1
                    if nv % 100 == 0:
                        print(f"[lora] ep{ep} {nv}/{len(jobs)} 영상, loss {tot / nv:.4f}, {time.time() - t0:.0f}s", flush=True)
            train_s = time.time() - t0
            v, lg = val_f1(ep)
            vm = seg_metrics(lg, v.target)
            hist.append({"epoch": ep, "train_loss": tot / max(1, nv), "val_f1": vm["f1"], "val_auroc": vm["auroc"],
                         "train_seconds": train_s, "epoch_seconds": time.time() - t0})
            print(f"[lora] ep{ep} 끝: loss {tot / max(1, nv):.4f}, val F1 {vm['f1']:.4f} AUROC {vm['auroc']:.4f}, "
                  f"학습 {train_s:.0f}s / 에폭 {time.time() - t0:.0f}s", flush=True)
            if vm["f1"] > best + 1e-4:
                best, bad = vm["f1"], 0
                best_state = ({k: v_.detach().cpu().clone() for k, v_ in enc.state_dict().items() if "lora_" in k},
                              {k: v_.detach().cpu().clone() for k, v_ in head.state_dict().items()})
            else:
                bad += 1
                if bad >= CFG["patience"]:
                    break

        # 최고 시점으로 되돌리고 보정·임계값
        enc.load_state_dict(best_state[0], strict=False)
        head.load_state_dict(best_state[1])
        extract(enc, val_rows, [18], feat_dir, dev, args.workers, "val(최종)")
        v = load_split("val", 18, feat_dir=feat_dir)
        lg = predict_logits(head, v, dev)
        T = fit_temperature(lg, v.target)
        thr = best_threshold(lg, v.target, T)
        train_total = time.time() - t_start
        torch.save({"model_name": base["model_name"], "lora_state": best_state[0], "state_dict": best_state[1],
                    "temperature": T, "val_best_threshold": thr, "seed": seed, "base": BASE[name], "lora_config": CFG},
                   CKPT / f"{tag}.pt")
        print(f"[lora] 체크포인트 저장, T={T:.3f}, thr={thr:.2f}, 학습 총 {train_total / 60:.1f}분", flush=True)

        # 테스트 특징(CRF 4종) 추출 → 평가
        t1 = time.time()
        extract(enc, test_rows, list(CRFS), feat_dir, dev, args.workers, "test")
        extract_s = time.time() - t1
        out = {"model": name, "seed": seed, "base": BASE[name], "config": CFG, "lora_params": n_lora,
               "train_seconds": train_total, "test_feature_seconds": extract_s, "history": hist,
               "temperature": T, "val_best_threshold": thr, "test": {}}
        for c in CRFS:
            d = load_split("test", c, feat_dir=feat_dir)
            recs = video_records(d, predict_logits(head, d, dev), T)
            res = {}
            for mode, th in (("val_thr", thr), ("ui80", 0.8)):
                e = evaluate(recs, th)
                r_ = np.concatenate([x["ratio"] for x in recs])
                p_ = np.concatenate([x["prob"] for x in recs])
                ok = ~np.isnan(r_) & ~np.isnan(p_)
                y, pr = r_[ok] >= 0.5, p_[ok] >= th
                e.update({"tp": int((y & pr).sum()), "fp": int((~y & pr).sum()), "fn": int((y & ~pr).sum()),
                          "tn": int((~y & ~pr).sum()), "accuracy": float((y == pr).mean())})
                res[mode] = e
            out["test"][str(c)] = res
            print(f"[lora] test CRF {c}: 정확도 {res['val_thr']['accuracy']:.4f} F1 {res['val_thr']['segment_f1']:.4f} "
                  f"AUROC {res['val_thr']['segment_auroc']:.4f}", flush=True)
    (REPO / "reports" / "results" / "train").mkdir(parents=True, exist_ok=True)
    (REPO / "reports" / "results" / "train" / f"{tag}.json").write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    (REPO / "reports" / "results" / f"e2_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[lora] 끝 → reports/results/e2_{tag}.json", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    main()
