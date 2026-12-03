"""최종 판단 모델(ml.fusion) 학습 데이터: 기존 파일만 ffmpeg로 이어 붙여 만든다(새 생성·다운로드 없음).

B5c가 학습 때 보지 않은 영상만 쓴다(B5c 점수가 부풀려지면 판단 모델이 B5c를 과신한다).
  - 실제: OpenVid-HD·GenBuster의 val·test split
  - AI:   AIGVDBench의 val·test split, VACE로 만든 같은 장면 삽입 클립(data.gen_extend)
종류(kind)
  real       실제 원본(같은 인코딩 과정을 거친다 — 재인코딩 자체가 단서가 되지 않게)
  real_edit      실제 + 다른 실제(편집본 fps로 맞춤)
  real_edit_fps  실제 30fps + 24·25fps 실제 → 편집 흔적(반복 프레임)이 생기지만 정답은 실제
  ai_insert  실제 + AI 클립(다른 장면) [+ 실제]               → AI 구간만 정답 1
  ai_same    실제 + 같은 장면에서 이어 생성한 AI [+ 실제]     → 차·강아지 영상과 같은 유형
  ai_whole   AI 클립 단독
편집본은 실제 영상의 fps·해상도(가로 최대 1280)로 맞춰 한 파일로 다시 인코딩한다(일반 편집기와 같은 과정).
차·강아지 영상은 쓰지 않는다(최종 시험용).

    uv run python -m data.fusion_data build      # → AITRACE_DATA/fusion/videos, items.jsonl
    uv run python -m data.fusion_data features   # → AITRACE_DATA/fusion/features.npz
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np

from data.common import DATA, RAW, SOURCES_JSONL, ffmpeg_exe, probe, read_jsonl, write_jsonl

OUT = DATA / "fusion"
VID = OUT / "videos"
ITEMS = OUT / "items.jsonl"
CROP_VACE = "crop=w='min(iw,ih*16/9)/1.5':h='min(ih,iw*9/16)/1.5'"  # VACE 생성 때와 같은 영역


def raw_of(m: dict) -> Path | None:
    sid = m["source_id"]
    if sid.startswith("real_ovhd_"):
        p = RAW / "modern_bench" / "openvid_hd" / m["raw_name"]
    elif sid.startswith("real_gbr_"):
        p = RAW / "modern_bench" / "genbuster_real" / m["raw_name"]
    elif sid.startswith("ai_mb_"):
        p = RAW / "modern_bench" / m["generator_id"] / m["raw_name"]
    else:
        return None
    return p if p.exists() else None


def pools():
    meta = {m["source_id"]: m for m in read_jsonl(RAW / "normalized_meta.jsonl")}
    reals, ais = [], []
    for s in read_jsonl(SOURCES_JSONL):
        if s.get("split") not in ("val", "test") or s["source_id"] not in meta:
            continue
        p = raw_of(meta[s["source_id"]])
        if p is None:
            continue
        x = {"id": s["source_id"], "path": p, "fps": float(meta[s["source_id"]]["native_fps"]),
             "dur": float(meta[s["source_id"]]["duration_s"]), "size": meta[s["source_id"]]["native_size"]}
        if s["source_id"].startswith(("real_ovhd_", "real_gbr_")) and x["fps"] >= 15:
            reals.append(x)
        elif s["source_id"].startswith("ai_mb_"):
            x["gen"] = s["generator_id"]
            ais.append(x)
    return reals, ais


def render(pieces: list[dict], fps: float, w: int, h: int, dst: Path):
    """pieces: [{path, ss, dur, crop(bool)}] → 하나의 영상. 각 조각을 같은 크기·fps로 맞춰 이어 붙인다."""
    args, chains = [ffmpeg_exe(), "-y", "-v", "error"], []
    for i, p in enumerate(pieces):
        args += ["-ss", f"{p['ss']:.3f}", "-t", f"{p['dur']:.3f}", "-i", str(p["path"])]
        pre = f"{CROP_VACE}," if p.get("crop") else ""
        chains.append(f"[{i}:v]{pre}scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
                      f"fps={fps:.3f},setsar=1,format=yuv420p[v{i}]")
    fc = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=0[out]"
    subprocess.run(args + ["-filter_complex", fc, "-map", "[out]", "-an", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "20", "-pix_fmt", "yuv420p", str(dst)], check=True, capture_output=True)


def out_size(size) -> tuple[int, int]:
    w, h = size
    if w > 1280:
        h, w = round(h * 1280 / w), 1280
    return w // 2 * 2, h // 2 * 2


def build(seed: int = 20261204):
    VID.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    reals, ais = pools()
    rng.shuffle(reals)
    rng.shuffle(ais)
    items = []

    def add(kind, group, pieces, labels, fps, size):
        vid = f"{kind}_{len(items):04d}"
        w, h = out_size(size)
        dst = VID / f"{vid}.mp4"
        if not dst.exists():
            try:
                render(pieces, fps, w, h, dst)
            except subprocess.CalledProcessError as e:
                print("건너뜀", vid, e.stderr[-200:].decode(errors="ignore"), flush=True)
                return
        # 1초 정답: 구간 안 AI 비율 ≥ 0.5
        t, spans = 0.0, []
        for p, lab in zip(pieces, labels):
            spans.append((t, t + p["dur"], lab))
            t += p["dur"]
        y = []
        for k in range(math.ceil(t - 1e-6)):
            a, b = k, min(k + 1, t)
            ai = sum(max(0, min(b, e) - max(a, s)) for s, e, lab in spans if lab)
            y.append(int(ai / (b - a) >= 0.5))
        items.append({"video": vid, "kind": kind, "group": group, "duration_s": round(t, 3), "y": y,
                      "pieces": [{"path": str(Path(p["path"]).relative_to(DATA)), "ss": p["ss"], "dur": p["dur"],
                                  "label": lab} for p, lab in zip(pieces, labels)]})
        if len(items) % 25 == 0:
            print(len(items), flush=True)

    def seg(x, length, start=None):
        length = min(length, x["dur"])
        ss = rng.uniform(0, x["dur"] - length) if start is None else start
        return {"path": x["path"], "ss": round(ss, 3), "dur": round(length, 3)}

    # 1) 실제 원본
    for r in reals:
        add("real", r["id"], [seg(r, min(r["dur"], 12.0), 0.0)], [0], r["fps"], r["size"])
    # 2) 실제 + 다른 실제 (다른 fps 영상을 이 영상 fps로 변환해 붙임)
    for i in range(150):
        a = reals[i % len(reals)]
        b = rng.choice([x for x in reals if x["id"] != a["id"]])
        pcs = [seg(a, rng.uniform(2, 6)), seg(b, rng.uniform(2, 5))]
        labs = [0, 0]
        if rng.random() < 0.5:
            pcs.append(seg(a, rng.uniform(2, 4)))
            labs.append(0)
        add("real_edit", a["id"], pcs, labs, a["fps"], a["size"])
    # 2b) 실제 + fps가 다른 실제 (30fps 영상에 24·25fps 영상을 붙임 → 편집 흔적이 생기지만 정답은 실제)
    hi = [x for x in reals if x["fps"] >= 29]
    lo = [x for x in reals if x["fps"] < 26]
    for i in range(100):
        a, b = hi[i % len(hi)], rng.choice(lo)
        pcs = [seg(a, rng.uniform(2, 6)), seg(b, rng.uniform(2, 5))]
        labs = [0, 0]
        if rng.random() < 0.5:
            pcs.append(seg(a, rng.uniform(2, 4)))
            labs.append(0)
        add("real_edit_fps", a["id"], pcs, labs, a["fps"], a["size"])
    # 3) 실제 + 다른 장면 AI [+ 실제]
    for i, ai in enumerate(ais[:180]):
        a = reals[(i * 7) % len(reals)]
        pcs = [seg(a, rng.uniform(2, 6)), seg(ai, min(ai["dur"], 6.0), 0.0)]
        labs = [0, 1]
        if rng.random() < 0.5:
            pcs.append(seg(a, rng.uniform(2, 4)))
            labs.append(0)
        add("ai_insert", a["id"], pcs, labs, a["fps"], a["size"])
    # 4) 같은 장면 AI (VACE): 실제 원본과 생성 클립을 생성 때와 같은 영역·크기로 맞춘다
    from data.gen_extend import GEN_FPS, LIST, OUT as EXT, gen_len
    meta = {m["source_id"]: m for m in read_jsonl(RAW / "normalized_meta.jsonl")}
    for x in read_jsonl(LIST):
        clip = EXT / f"{x['id']}.mp4"
        if not clip.exists():
            continue
        raw = DATA / x["raw"]
        fps = float(meta[x["real_id"]]["native_fps"])
        g = gen_len(x["mode"]) / GEN_FPS
        rd = float(meta[x["real_id"]]["duration_s"])
        pcs, labs = [], []
        if x["mode"] in ("ext", "mid"):
            L = min(x["t_s"], 5.0)
            pcs.append({"path": raw, "ss": x["t_s"] - L, "dur": L, "crop": True}); labs.append(0)
        pcs.append({"path": clip, "ss": 0.0, "dur": g}); labs.append(1)
        if x["mode"] in ("pre", "mid"):
            s0 = x["t_s"] if x["mode"] == "pre" else x["t2_s"]
            L = min(rd - s0, 5.0)
            if L > 0.5:
                pcs.append({"path": raw, "ss": s0, "dur": L, "crop": True}); labs.append(0)
        add("ai_same", x["real_id"], pcs, labs, fps, (960, 544))
    # 5) AI 단독
    for ai in ais[180:]:
        add("ai_whole", ai["id"], [seg(ai, min(ai["dur"], 10.0), 0.0)], [1], max(ai["fps"], 15.0), ai["size"])
    write_jsonl(ITEMS, items)
    import collections
    print("완료", len(items), dict(collections.Counter(i["kind"] for i in items)))


def _cpu_feats(path: str) -> dict:
    from ml.consistency import detect as noise_detect
    from ml.edit_traces import detect as trace_detect
    try:
        return {"noise": noise_detect(path), "traces": trace_detect(path)}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def b5c_scorer():
    """웹과 같은 과정으로 1초 B5c 점수를 낸다."""
    import tempfile
    import torch
    from ml.explain import score_fn
    from ml.infer import _encoder, load_model
    from ml.preprocess import normalize_video, sample_frames, to_clip_tensor
    from ml.windows import build_windows
    model, T, _ = load_model()
    enc = _encoder("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(enc.device)
    f = score_fn(model, T)

    def run(path: Path, duration: float) -> np.ndarray:
        with tempfile.TemporaryDirectory() as td:
            times, frames, valid = sample_frames(normalize_video(path, Path(td) / "n.mp4"))
        x = torch.from_numpy(enc.encode(to_clip_tensor(frames)).astype(np.float32)).to(enc.device)
        w = build_windows("x", duration, times, valid)
        xx = x[torch.from_numpy(w.idx).to(enc.device)]
        with torch.no_grad():
            return f(xx, torch.from_numpy(w.mask).to(enc.device), torch.from_numpy(w.in_seg).to(enc.device)).cpu().numpy()
    return run


def features(workers: int = 4):
    from concurrent.futures import ProcessPoolExecutor
    from ml.fusion import segment_features
    items = read_jsonl(ITEMS)
    cache_p = OUT / "cpu_cache.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    todo = [i["video"] for i in items if i["video"] not in cache]
    print(f"노이즈·편집 흔적 측정 {len(todo)}개", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for k, (v, r) in enumerate(zip(todo, ex.map(_cpu_feats, [str(VID / f"{v}.mp4") for v in todo]))):
            cache[v] = r
            if k % 25 == 0:
                cache_p.write_text(json.dumps(cache), encoding="utf-8")
                print("cpu", k, len(todo), flush=True)
    cache_p.write_text(json.dumps(cache), encoding="utf-8")
    run = b5c_scorer()
    X, y, grp, kind, vid = [], [], [], [], []
    for k, it in enumerate(items):
        c = cache.get(it["video"]) or {}
        if "error" in c or not c:
            continue
        s = run(VID / f"{it['video']}.mp4", it["duration_s"])
        n = min(len(s), len(it["y"]))
        F = segment_features(n, s, c["noise"], c["traces"])
        X.append(F); y += it["y"][:n]
        grp += [it["group"]] * n; kind += [it["kind"]] * n; vid += [it["video"]] * n
        if k % 50 == 0:
            print("b5c", k, len(items), flush=True)
    np.savez(OUT / "features.npz", X=np.concatenate(X), y=np.array(y), group=np.array(grp), kind=np.array(kind),
             video=np.array(vid))
    print("특징 저장", sum(len(a) for a in X), "구간")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "features"])
    a = ap.parse_args()
    {"build": build, "features": features}[a.cmd]()
