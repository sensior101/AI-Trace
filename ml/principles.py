"""AI 생성 흔적 '원칙' 후보를 원본 해상도 영상에서 측정한다.

후보마다 실제/AI 분포를 비교해 구분력(AUROC)·생성기별 일관성·화질 변화에 대한 강건성을 본다.
값은 1초 창 단위로 재고, 영상 단위로는 중앙값을 쓴다.

사용: python -m ml.principles measure   → reports/results/principles_raw.csv
      python -m ml.principles analyze   → reports/results/principles_table.md
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "ai-trace-data"
RAW = DATA / "raw"
OUT_CSV = ROOT / "reports" / "results" / "principles_raw.csv"
OUT_MD = ROOT / "reports" / "results" / "principles_table.md"

GROUPS = {  # 그룹 이름 → (라벨, glob)
    "real_kinetics": (0, RAW / "kinetics" / "clips", "*.mp4"),
    "real_phone": (0, RAW / "phone", "*"),
    "ai_wan21": (1, RAW / "modern" / "wan21", "*.mp4"),
    "ai_genvideo": (1, RAW / "genvideo_val" / "GenVideo-Val" / "Fake", "**/*.mp4"),
}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

CROP = 384          # 가운데 정사각 크롭 (축소하지 않는다: 노이즈 보존)
N_FRAMES = 16       # 영상마다 연속 프레임 수
FEATURES = ["noise_level", "noise_tcorr", "grid_peak", "hf_flicker", "warp_error", "sharpness", "detail_ratio"]
DESC = {
    "noise_level": "센서 노이즈 양 (평탄 영역 잔차 표준편차)",
    "noise_tcorr": "노이즈의 프레임 간 상관 (실제 센서 노이즈는 무작위 → 낮음)",
    "grid_peak": "주파수 격자 피크 (업샘플링 규칙 무늬)",
    "hf_flicker": "세부 질감 깜빡임 (고주파 에너지의 시간 변동)",
    "warp_error": "움직임 불일치 (광류로 옮긴 이전 프레임과의 오차 / 질감량)",
    "sharpness": "선명도 (라플라시안 분산, log)",
    "detail_ratio": "선명 영역 비율 (초점 분포)",
}


def read_frames(path: Path, n=N_FRAMES):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > n * 3:
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)  # 앞부분 페이드·로고 회피
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = g.shape
        c = min(CROP, h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        frames.append(g[y0:y0 + c, x0:x0 + c])
    cap.release()
    return frames


def residual(g):
    return g - cv2.GaussianBlur(g, (0, 0), 1.0)


def measure(frames) -> dict:
    if len(frames) < 4:
        return {}
    res = [residual(g) for g in frames]
    # 평탄 영역: 그래디언트 하위 30%
    out = {}
    lv, tc, gp, hf, we, sh, dr = [], [], [], [], [], [], []
    for i, (g, r) in enumerate(zip(frames, res)):
        gx = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 2), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 2), cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        flat = mag < np.percentile(mag, 30)
        lv.append(1.4826 * np.median(np.abs(r[flat] - np.median(r[flat]))))
        lap = cv2.Laplacian(g, cv2.CV_32F)
        sh.append(np.log1p(lap.var()))
        loc = cv2.blur(lap * lap, (16, 16))
        dr.append(float((loc > np.median(loc) * 4).mean()))
        hf.append(float((r * r).mean()))
        # 주파수 격자: 잔차 스펙트럼의 방사 평균 대비 최대 돌출
        F = np.abs(np.fft.fftshift(np.fft.fft2(r)))
        c = F.shape[0] // 2
        F[c - 3:c + 4, c - 3:c + 4] = 0
        logF = np.log1p(F)
        bg = cv2.medianBlur(logF.astype(np.float32), 5)
        gp.append(float(np.percentile(logF - bg, 99.95)))
        if i:
            a, b = res[i - 1][flat], r[flat]
            if a.std() > 1e-6 and b.std() > 1e-6:
                tc.append(float(np.corrcoef(a, b)[0, 1]))
            p8, c8 = frames[i - 1].astype(np.uint8), g.astype(np.uint8)
            flow = cv2.calcOpticalFlowFarneback(p8, c8, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            hh, ww = g.shape
            mx, my = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
            warped = cv2.remap(frames[i - 1], mx + flow[..., 0], my + flow[..., 1], cv2.INTER_LINEAR)
            tex = mag > np.percentile(mag, 70)
            err = np.abs(warped - g)[tex].mean()
            we.append(float(err / (mag[tex].mean() + 1e-3)))
    hfa = np.array(hf)
    out["noise_level"] = float(np.median(lv))
    out["noise_tcorr"] = float(np.median(tc)) if tc else np.nan
    out["grid_peak"] = float(np.median(gp))
    out["hf_flicker"] = float(np.std(np.diff(np.log(hfa + 1e-6))))
    out["warp_error"] = float(np.median(we)) if we else np.nan
    out["sharpness"] = float(np.median(sh))
    out["detail_ratio"] = float(np.median(dr))
    return out


def degrade(src: Path, dst: Path, kind: str) -> bool:
    """실제 영상을 일부러 망가뜨려 '화질 지름길'인지 확인한다."""
    vf = {
        "crf35": "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "half": "scale=trunc(iw/4)*2:-2:flags=area,scale=trunc(iw)*2:-2:flags=bicubic",
        "grade": "eq=contrast=1.25:saturation=1.3:gamma=0.9,curves=preset=medium_contrast",
        "denoise": "hqdn3d=6:6:8:8",
    }[kind]
    crf = "35" if kind == "crf35" else "18"
    from data.common import ffmpeg_exe
    r = subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), "-t", "6", "-vf", vf,
                        "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p", "-an", str(dst)])
    return r.returncode == 0


def list_videos():
    for name, (label, d, pat) in GROUPS.items():
        for p in sorted(d.glob(pat)):
            if p.is_file() and p.suffix.lower() in VIDEO_EXT:
                yield name, label, p


def cmd_measure(args):
    rows = []
    vids = list(list_videos())
    tmp = Path(tempfile.mkdtemp())
    for k, (group, label, p) in enumerate(vids):
        variants = [("orig", p)]
        if label == 0 and args.robust:
            for kind in ("crf35", "half", "grade", "denoise"):
                dst = tmp / f"{k}_{kind}.mp4"
                if degrade(p, dst, kind):
                    variants.append((kind, dst))
        for var, vp in variants:
            m = measure(read_frames(vp))
            if not m:
                continue
            h, w = cv2.VideoCapture(str(p)).read()[1].shape[:2] if var == "orig" else (0, 0)
            rows.append({"group": group, "label": label, "variant": var, "video": p.name, "h": h, "w": w, **m})
        print(f"[{k + 1}/{len(vids)}] {group} {p.name}", flush=True)
    OUT_CSV.parent.mkdir(exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("저장", OUT_CSV, len(rows))


def auroc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    neg, pos = neg[~np.isnan(neg)], pos[~np.isnan(pos)]
    if not len(neg) or not len(pos):
        return np.nan
    allv = np.concatenate([neg, pos])
    ranks = allv.argsort().argsort() + 1.0
    rp = ranks[len(neg):].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cmd_analyze(args):
    import pandas as pd
    df = pd.read_csv(OUT_CSV)
    orig = df[df.variant == "orig"]
    lines = ["# AI 흔적 원칙 후보 검증", "",
             f"실제 {int((orig.label == 0).sum())}개, AI {int((orig.label == 1).sum())}개 (원본 해상도, 가운데 {CROP}px 크롭)", "",
             "AUROC > 0.5: 값이 클수록 AI, < 0.5: 값이 작을수록 AI. 방향 일관 = 모든 실제×AI 그룹 쌍에서 같은 방향.", "",
             "| 후보 | 전체 AUROC | 그룹 쌍별 AUROC | 방향 일관 | 실제를 망가뜨렸을 때 AI쪽으로 이동 (crf35/half/grade/denoise) |",
             "|---|---|---|---|---|"]
    reals = [g for g in GROUPS if GROUPS[g][0] == 0]
    ais = [g for g in GROUPS if GROUPS[g][0] == 1]
    for f in FEATURES:
        a = auroc(orig[orig.label == 0][f], orig[orig.label == 1][f])
        pairs = {f"{r[5:]}×{x[3:]}": auroc(orig[orig.group == r][f], orig[orig.group == x][f]) for r in reals for x in ais}
        same = all((v - 0.5) * (a - 0.5) > 0 for v in pairs.values() if not np.isnan(v))
        sign = 1 if a >= 0.5 else -1
        shifts = []
        base = orig[orig.label == 0].set_index("video")[f]
        for kind in ("crf35", "half", "grade", "denoise"):
            d = df[df.variant == kind].set_index("video")[f]
            common = base.index.intersection(d.index)
            if len(common):
                # 실제 영상 원본 대비 '망가진' 버전이 AI 쪽으로 간 비율
                shifts.append(f"{((d[common] - base[common]) * sign > 0).mean() * 100:.0f}%")
            else:
                shifts.append("-")
        lines.append(f"| {DESC[f]} | {a:.2f} | " + ", ".join(f"{k} {v:.2f}" for k, v in pairs.items())
                     + f" | {'예' if same else '아니오'} | {' / '.join(shifts)} |")
    lines += ["", "## 그룹별 중앙값", "", "| 후보 | " + " | ".join(GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    for f in FEATURES:
        lines.append(f"| {f} | " + " | ".join(f"{orig[orig.group == g][f].median():.3g}" for g in GROUPS) + " |")
    lines += ["", "## 해상도 (교란 확인용)", ""]
    for g in GROUPS:
        s = orig[orig.group == g]
        lines.append(f"- {g}: {len(s)}개, 높이 중앙값 {s.h.median():.0f}px")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "analyze"])
    ap.add_argument("--no-robust", dest="robust", action="store_false")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    {"measure": cmd_measure, "analyze": cmd_analyze}[a.cmd](a)
