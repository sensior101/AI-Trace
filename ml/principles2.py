"""원칙 후보 2차: foundation 모델로 움직임·시간 일관성을 측정한다.

- RAFT(torchvision raft_small, 사전학습 광류): 정방향·역방향 광류로 가림 영역을 빼고 움직임 불일치를 잰다.
- DINOv2(facebook/dinov2-small): 패치 특징을 다음 프레임의 가장 비슷한 패치와 맞춰 보고,
  같은 물체의 특징이 얼마나 유지되는지(형태 변형·질감 재생성)를 잰다.
영상 전체 평균 대신 영역별 값의 상위 분위수를 같이 본다(국소 흔적이 희석되지 않게).

사용: python -m ml.principles2 measure  → reports/results/principles2_raw.csv (로컬)
      python -m ml.principles2 analyze  → reports/results/principles2_table.md
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ml.principles import RAW, VIDEO_EXT, auroc, degrade, measure as measure_v1

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "reports" / "results" / "principles2_raw.csv"
OUT_MD = ROOT / "reports" / "results" / "principles2_table.md"
GV = RAW / "genvideo_val" / "GenVideo-Val"

CROP = 256
N_FRAMES = 9
STRIDE = 1

FEATURES_V2 = {
    "raft_warp": "움직임 불일치 (RAFT, 가림 제외 / 질감량)",
    "raft_warp_p90": "움직임 불일치 상위 10% 영역",
    "raft_fb": "정·역방향 광류 불일치 비율 (물체가 따라가지지 않음)",
    "dino_match": "DINOv2 패치 대응 유사도 (높을수록 형태 유지)",
    "dino_match_p10": "DINOv2 대응 유사도 하위 10% 영역 (국소 변형)",
    "dino_flicker": "DINOv2 대응 유사도의 시간 변동",
    "dino_cls_step": "프레임 간 전체 특징 변화량",
}
V1 = ["noise_level", "noise_tcorr", "grid_peak", "hf_flicker", "warp_error", "sharpness", "detail_ratio"]


def groups():
    out = [("real_kinetics", 0, sorted((RAW / "kinetics" / "clips").glob("*.mp4"))),
           ("real_phone", 0, sorted(p for p in (RAW / "phone").glob("*") if p.suffix.lower() in VIDEO_EXT)),
           ("real_genvideo", 0, sorted((GV / "Real").glob("*.mp4"))),
           ("ai_wan21", 1, sorted((RAW / "modern" / "wan21").glob("*.mp4")))]
    for d in sorted((GV / "Fake").iterdir()):
        if d.is_dir():
            out.append((f"ai_{d.name.lower()}", 1, sorted(d.glob("*.mp4"))))
    return out


def groups_modern(n_ai=20, n_real=70, seed=0):
    """최신 생성기 세트. 실제 쪽도 고화질(OpenVid-HD)과 일반 화질(GenBuster)을 같이 넣어 화질 지름길을 막는다."""
    import random
    mb = RAW / "modern_bench"
    rng = random.Random(seed)

    def pick(d, n):
        ps = sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXT)
        return sorted(rng.sample(ps, min(n, len(ps))))

    out = [("real_openvid", 0, pick(mb / "openvid_hd", n_real)),
           ("real_genbuster", 0, pick(mb / "genbuster_real", n_real)),
           ("real_phone", 0, sorted(p for p in (RAW / "phone").glob("*") if p.suffix.lower() in VIDEO_EXT)),
           ("ai_wan21", 1, pick(RAW / "modern" / "wan21", n_ai))]
    for d in sorted(mb.iterdir()):
        if d.is_dir() and d.name not in ("openvid_hd", "genbuster_real"):
            out.append((f"ai_{d.name}", 1, pick(d, n_ai)))
    return out


def read_rgb(path: Path, n=N_FRAMES, crop=CROP):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > n * 3:
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
    fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        s = min(h, w)
        f = f[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]  # 가운데 정사각
        if s != crop:
            f = cv2.resize(f, (crop, crop), interpolation=cv2.INTER_AREA)
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return fr


def read_gray_native(path: Path, n=16, crop=384):
    from ml.principles import read_frames
    return read_frames(path, n)


class Models:
    def __init__(self):
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        from transformers import AutoImageProcessor, AutoModel
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.raft = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.no_grad()
    def flow(self, a, b):
        return self.raft(a, b)[-1]

    @torch.no_grad()
    def dino_tokens(self, x):  # x: N,3,224,224 정규화됨
        o = self.dino(pixel_values=x).last_hidden_state
        return o[:, 0], o[:, 1:]  # CLS, 패치(16x16)


def warp(img, flow):
    n, _, h, w = img.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    gx = (xx[None] + flow[:, 0]) / (w - 1) * 2 - 1
    gy = (yy[None] + flow[:, 1]) / (h - 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), align_corners=True)


def measure_v2(M: Models, frames) -> dict:
    if len(frames) < 4:
        return {}
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0  # T,3,H,W
    a, b = x[:-1], x[1:]
    fwd = M.flow(a * 2 - 1, b * 2 - 1)
    bwd = M.flow(b * 2 - 1, a * 2 - 1)
    # 가림: 정방향 후 역방향으로 돌아왔을 때 어긋나는 곳
    bwd_w = warp(bwd, fwd)
    fb = (fwd + bwd_w).norm(dim=1)
    mag = fwd.norm(dim=1) + bwd_w.norm(dim=1)
    occ = fb > 0.01 * mag + 0.5
    gray = x.mean(1, keepdim=True)
    warped = warp(gray[1:], fwd)  # b를 a 시점으로
    err = (warped - gray[:-1]).abs()[:, 0]
    gxy = torch.stack(torch.gradient(gray[:-1, 0], dim=(1, 2))).norm(dim=0)
    tex = gxy > gxy.flatten(1).quantile(0.6, dim=1)[:, None, None]
    valid = tex & ~occ
    out = {}
    if valid.any():
        ratio = err[valid] / (gxy[valid] + 1e-3)
        out["raft_warp"] = float(ratio.median())
        # 영역별: 32px 블록마다 평균 후 상위 10%
        num = F.avg_pool2d((err * valid).unsqueeze(1), 32)
        den = F.avg_pool2d((gxy * valid).unsqueeze(1), 32) + 1e-3
        blk = (num / den).flatten()
        cnt = F.avg_pool2d(valid.float().unsqueeze(1), 32).flatten()
        blk = blk[cnt > 0.1]
        out["raft_warp_p90"] = float(blk.quantile(0.9)) if len(blk) else np.nan
    else:
        out["raft_warp"] = out["raft_warp_p90"] = np.nan
    out["raft_fb"] = float(occ.float().mean())

    xi = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    cls, pt = M.dino_tokens((xi - M.mean) / M.std)
    pt = F.normalize(pt, dim=-1)  # T,256,D
    sims = []
    for t in range(len(pt) - 1):
        s = pt[t] @ pt[t + 1].T  # 256x256
        # 이웃(±3패치) 안에서 가장 비슷한 패치
        idx = torch.arange(256)
        r, c = idx // 16, idx % 16
        near = ((r[:, None] - r[None]).abs() <= 3) & ((c[:, None] - c[None]).abs() <= 3)
        sims.append(s.masked_fill(~near, -1).max(1).values)
    S = torch.stack(sims)  # T-1, 256
    out["dino_match"] = float(S.mean())
    out["dino_match_p10"] = float(S.quantile(0.1, dim=1).median())
    out["dino_flicker"] = float(S.mean(1).std() + (S.std(0).mean()))
    c = F.normalize(cls, dim=-1)
    out["dino_cls_step"] = float((1 - (c[:-1] * c[1:]).sum(-1)).median())
    return out


def cmd_measure(args):
    M = Models()
    gs = groups()
    vids = [(g, lab, p) for g, lab, ps in gs for p in ps]
    tmp = Path(tempfile.mkdtemp())
    rows = []
    OUT_CSV.parent.mkdir(exist_ok=True)
    for k, (g, lab, p) in enumerate(vids):
        variants = [("orig", p)]
        if lab == 0:
            for kind in ("crf35", "half", "grade", "denoise"):
                dst = tmp / f"{k}_{kind}.mp4"
                if degrade(p, dst, kind):
                    variants.append((kind, dst))
        for var, vp in variants:
            try:
                m2 = measure_v2(M, read_rgb(vp))
                m1 = measure_v1(read_gray_native(vp))
            except Exception as e:  # 손상 영상은 건너뛴다
                print("  건너뜀", p.name, var, e, flush=True)
                continue
            if m2 and m1:
                rows.append({"group": g, "label": lab, "variant": var, "video": p.name, **m1, **m2})
            if var != "orig":
                vp.unlink(missing_ok=True)
        print(f"[{k + 1}/{len(vids)}] {g} {p.name}", flush=True)
        if (k + 1) % 20 == 0 or k + 1 == len(vids):
            with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
    print("저장", OUT_CSV, len(rows))


def cmd_analyze(args):
    import pandas as pd
    df = pd.read_csv(OUT_CSV)
    o = df[df.variant == "orig"]
    reals = sorted(o[o.label == 0].group.unique())
    ais = sorted(o[o.label == 1].group.unique())
    feats = V1 + list(FEATURES_V2)
    L = ["# 원칙 후보 2차 측정 (자동 생성 표)", "",
         "실제 " + ", ".join(f"{g} {int((o.group == g).sum())}" for g in reals),
         "AI " + ", ".join(f"{g} {int((o.group == g).sum())}" for g in ais), "",
         "일관성 = 실제×AI 그룹 쌍 중 전체와 같은 방향(AUROC 0.5 기준)인 비율. "
         "지름길 = 실제 영상을 망가뜨렸을 때 AI 쪽으로 이동한 비율(압축/저해상도/색보정/노이즈제거).", "",
         "| 후보 | 전체 AUROC | 일관성 | 최악 쌍 | " + " | ".join(a[3:] for a in ais) + " | 지름길 |",
         "|---" * (5 + len(ais)) + "|"]
    for f in feats:
        a = auroc(o[o.label == 0][f], o[o.label == 1][f])
        sign = 1 if a >= 0.5 else -1
        pairs = {(r, x): auroc(o[o.group == r][f], o[o.group == x][f]) for r in reals for x in ais}
        vals = [v for v in pairs.values() if not np.isnan(v)]
        cons = np.mean([(v - 0.5) * sign > 0 for v in vals])
        worst = min(vals, key=lambda v: (v - 0.5) * sign)
        per_ai = [auroc(o[o.label == 0][f], o[o.group == x][f]) for x in ais]
        base = o[o.label == 0].set_index("video")[f]
        sh = []
        for kind in ("crf35", "half", "grade", "denoise"):
            d = df[df.variant == kind].set_index("video")[f]
            d = d[~d.index.duplicated()]
            cm = base[~base.index.duplicated()].index.intersection(d.index)
            sh.append(f"{((d[cm] - base[~base.index.duplicated()][cm]) * sign > 0).mean() * 100:.0f}" if len(cm) else "-")
        L.append(f"| {FEATURES_V2.get(f, f)} | {a:.2f} | {cons * 100:.0f}% | {worst:.2f} | "
                 + " | ".join(f"{v:.2f}" for v in per_ai) + f" | {'/'.join(sh)} |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "analyze"])
    ap.add_argument("--set", choices=["old", "modern"], default="old",
                    help="modern: 2024~25 생성기(AIGVDBench)와 고화질 실제 영상(OpenVid-HD, GenBuster)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    if a.set == "modern":
        OUT_CSV = ROOT / "reports" / "results" / "principles3_raw.csv"
        OUT_MD = ROOT / "reports" / "results" / "principles3_table.md"
        groups = groups_modern
    {"measure": cmd_measure, "analyze": cmd_analyze}[a.cmd](a)
