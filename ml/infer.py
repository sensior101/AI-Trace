"""웹 데모용 추론. 계약: contracts/README.md 2절의 predict().

사용 모델: 환경변수 AITRACE_MODEL(예: "B5c_seed0"). 없으면 B5c → B5 → B4 → B3p → B1 → B0 순서로 있는 체크포인트를 쓴다.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from data.common import DATA
from ml.explain import frame_mask_deltas, heatmap_rgba, patch_heatmap, score_fn
from ml.models import build
from ml.windows import OFFSETS, build_windows

CKPT_DIR = DATA / "checkpoints"
EVIDENCE_MIN_SCORE = 60      # 이 점수 이상 구간만 근거를 계산한다
PATCH_MIN_SCORE = 80         # 패치 히트맵은 빨간 구간만(계산량)
TOP_FRAMES = 2
LIMITATIONS = ["기여 영역은 생성 여부의 확정 증거가 아닙니다.",
               "점수는 이 모델이 학습한 생성기·영상 분포에서만 의미가 있습니다."]


def _level(score):
    if score is None:
        return "unknown"
    return "high" if score >= 80 else "elevated" if score >= 60 else "uncertain" if score >= 30 else "low"


@lru_cache(maxsize=1)
def load_model(name: str | None = None):
    name = name or os.environ.get("AITRACE_MODEL")
    cands = [name] if name else ["B5c_seed0", "B5_seed0", "B4_seed0", "B3p_seed0", "B1_seed0", "B0_seed0"]
    for c in cands:
        p = CKPT_DIR / f"{c}.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = build(ck["model_name"])
            m.load_state_dict(ck["state_dict"])
            return m.eval(), float(ck["temperature"]), c
    raise FileNotFoundError(f"체크포인트 없음: {cands} in {CKPT_DIR}")


@lru_cache(maxsize=2)
def _encoder(device: str = "cuda"):
    from ml.features import FrameEncoder
    return FrameEncoder(device=device)


def _save_png(arr: np.ndarray, path: Path):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def predict(video_path: str | Path, out_dir: str | Path,
            progress: Callable[[str, int], None] | None = None) -> dict:
    import av
    from ml.preprocess import normalize_video, sample_frames, to_clip_tensor
    from tools.gpu_lock import try_gpu_lock

    progress = progress or (lambda s, p: None)
    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    progress("decoding", 5)
    try:
        with av.open(str(video_path)) as c:
            duration = float(c.duration) / 1e6 if c.duration else 0.0
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"UNDECODABLE: {e!r}")
    with tempfile.TemporaryDirectory() as td:
        norm = normalize_video(video_path, Path(td) / "norm.mp4")
        times, frames, valid = sample_frames(norm)
    if duration <= 0:
        duration = len(times) / 4
    try:  # 편집 흔적(원본 fps의 복제 프레임). 모델 점수와 별개인 근거라 실패해도 점수는 낸다
        from ml.edit_traces import detect
        traces = detect(video_path)
    except Exception:  # noqa: BLE001
        traces = None
    try:  # 영상 내부 노이즈 일관성(참고 근거)
        from ml.consistency import detect as noise_detect
        noise = noise_detect(video_path)
    except Exception:  # noqa: BLE001
        noise = None
    progress("decoding", 25)

    model, T, model_id = load_model()
    # GPU를 다른 작업(학습·생성)이 쓰는 중이면 기다리지 않고 CPU로 돈다
    with try_gpu_lock("web:predict") as got_gpu:
        enc = _encoder("cuda" if got_gpu and torch.cuda.is_available() else "cpu")
        dev = enc.device
        max_patch = 999 if dev == "cuda" else 3  # CPU에서는 패치 히트맵을 상위 3구간만
        model = model.to(dev)
        progress("inference", 35)
        feats = torch.from_numpy(enc.encode(to_clip_tensor(frames)).astype(np.float32)).to(dev)
        w = build_windows("upload", duration, times, valid)
        x = feats[torch.from_numpy(w.idx).to(dev)]
        mask, in_seg = torch.from_numpy(w.mask).to(dev), torch.from_numpy(w.in_seg).to(dev)
        score = score_fn(model, T)
        with torch.no_grad():
            raw = score(x, mask, in_seg).cpu().numpy()
        progress("inference", 65)

        segs = []
        for k, (a, b) in enumerate(w.bounds):
            r = None if math.isnan(raw[k]) else round(float(raw[k]), 2)
            s = None if r is None else int(r + 0.5)
            segs.append({"id": f"s{k}", "start_s": round(a, 3), "end_s": round(b, 3), "score": s, "raw_score": r,
                         "model_score": r, "decided_by": "model", "level": _level(s), "evidence_status": "not_computed"})
        fusion_x = _final_judgment(segs, raw, noise, traces)

        progress("explaining", 70)
        ev_dir = out_dir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        nchg = (noise or {}).get("change")
        targets = [s for s in segs if s["score"] is not None
                   and (s["score"] >= EVIDENCE_MIN_SCORE or _trace_for(traces, s)
                        or _in_noise(nchg, s))]
        for n, s in enumerate(targets):
            k = int(s["id"][1:])
            tr = _trace_for(traces, s)
            if s["score"] < EVIDENCE_MIN_SCORE:  # 점수는 낮지만 편집 흔적·노이즈 변화가 있는 구간: 그 근거만
                what = "다른 영상을 이어 붙인 편집 흔적" if tr else "영상의 나머지와 다른 노이즈 수준"
                ev = {"segment_id": s["id"], "evidence_status": "ready", "method": "edit_trace", "frames": [],
                      "summary": f"최종 점수는 {s['score']}점(B5c 모델 {_ms(s)}점)으로 낮지만, 이 구간에서 {what}이 측정됐습니다.",
                      "details": _details(s, segs, model_id, None, None, traces, tr, noise, fusion_x),
                      "limitations": LIMITATIONS}
                s["evidence_status"] = "ready"
                (ev_dir / f"{s['id']}.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
                continue
            try:
                base, deltas = frame_mask_deltas(score, x[k], mask[k], in_seg[k])
                order = [j for j in np.argsort(-np.nan_to_num(deltas, nan=-1e9)) if not np.isnan(deltas[j])][:TOP_FRAMES]
                items, heat_info = [], None
                for rank, j in enumerate(order):
                    t = float(w.bounds[k][0] + OFFSETS[j])
                    row = int(w.idx[k, j])
                    tag = f"{s['id']}_{int(round(t * 100)):05d}"
                    _save_png(frames[row], out_dir / "assets" / f"frame_{tag}.png")
                    heat_id = None
                    if rank == 0 and s["score"] >= PATCH_MIN_SCORE and deltas[j] > 0 and max_patch > 0:
                        max_patch -= 1
                        hm = patch_heatmap(score, enc, frames[row], j, x[k], mask[k], in_seg[k])
                        h, wd, _ = frames[row].shape
                        _save_png(heatmap_rgba(hm, h, wd), out_dir / "assets" / f"heat_{tag}.png")
                        heat_id = f"heat_{tag}"
                        heat_info = _heat_desc(hm)
                    items.append({"time_s": round(t, 3), "delta_score": round(float(np.clip(deltas[j], -100, 100)), 1),
                                  "image_asset_id": f"frame_{tag}", "heatmap_asset_id": heat_id})
                top = items[0] if items else None
                head = (f"최종 점수 {s['score']}점 중 " if s.get("decided_by") == "fusion" else "") + f"B5c 모델 점수({_ms(s)}점) 기준: "
                if top is None:
                    summary = head + "이 구간은 유효한 프레임이 하나뿐이라 프레임별 기여도를 계산할 수 없습니다."
                elif top["delta_score"] > 0:
                    summary = (head + f"{top['time_s']:.2f}초 프레임을 빼고 다시 계산하면 B5c 점수가 {top['delta_score']:.1f}점 낮아집니다."
                               + (" 히트맵은 그 프레임에서 가렸을 때 B5c 점수가 가장 많이 떨어진 영역입니다." if top["heatmap_asset_id"] else ""))
                else:
                    summary = head + "어느 프레임 하나를 빼도 B5c 점수가 낮아지지 않습니다. B5c 점수가 창 전체에 고르게 의존합니다."
                ev = {"segment_id": s["id"], "evidence_status": "ready",
                      "method": "frame_mask+patch_occlusion" if any(i["heatmap_asset_id"] for i in items) else "frame_mask",
                      "frames": items, "summary": summary,
                      "details": _details(s, segs, model_id, items, heat_info, traces, tr, noise, fusion_x),
                      "limitations": LIMITATIONS}
                s["evidence_status"] = "ready"
            except Exception as e:  # noqa: BLE001 - 근거 실패는 점수를 지우지 않는다
                ev = {"segment_id": s["id"], "evidence_status": "unavailable", "method": "frame_mask", "frames": [],
                      "summary": f"근거 계산 중 오류가 발생해 근거를 제공할 수 없습니다. 점수는 유효합니다. ({type(e).__name__})",
                      "limitations": []}
                s["evidence_status"] = "unavailable"
            (ev_dir / f"{s['id']}.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
            progress("explaining", 70 + int(20 * (n + 1) / max(1, len(targets))))

    progress("saving", 95)
    high, cur = [], None
    for s in segs:
        if s["score"] is not None and s["score"] >= 80:
            if cur and abs(cur["end_s"] - s["start_s"]) < 1e-6:
                cur["end_s"] = s["end_s"]
            else:
                cur = {"start_s": s["start_s"], "end_s": s["end_s"]}
                high.append(cur)
        else:
            cur = None
    nulls = [s for s in segs if s["score"] is None]
    return {
        "schema_version": "1.0", "job_id": None, "status": "partial" if nulls else "completed",
        "model_version": model_id, "duration_s": round(duration, 3), "sample_fps": 4, "threshold": 80,
        "temperature": round(T, 4), "video_url": None, "segments": segs, "high_ranges": high,
        "warnings": [f"{s['start_s']:.1f}–{s['end_s']:.1f}초 구간은 프레임을 읽지 못해 점수가 없습니다." for s in nulls],
        "edit_traces": None if traces is None else {k: v for k, v in traces.items() if k != "per_second"},
        "noise_change": None if noise is None else noise.get("change"),
    }


RESULTS = Path(__file__).resolve().parents[1] / "reports" / "results"


def _result(name: str) -> dict:
    try:
        return json.loads((RESULTS / name).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 결과 파일이 없으면 수치 없이 설명한다
        return {}


def _measure_stats() -> dict | None:
    """ml.measure_check 결과: 실제 촬영 영상에서 노이즈 변화·두 측정 일치가 잘못 나온 비율."""
    t = (_result("measure_fp.json").get("실제 영상") or {}).get("합계")
    if not t or not t.get("n"):
        return None
    return {"n": t["n"], "noise": t["noise"], "joint": t["joint"],
            "noise_pct": 100 * t["noise"] / t["n"], "joint_pct": 100 * t["joint"] / t["n"]}


def _model_stats(prefix: str) -> dict | None:
    """ml.compare_modern 결과: 최신 시험 세트의 AUROC와 실제 영상 80점 이상 비율(seed 3개 평균)."""
    for name, v in (_result("modern_compare.json").get("models") or {}).items():
        if name.split(" ")[0] == prefix:
            return v
    return None


def _ms(s) -> int:
    return int((s["model_score"] if s.get("model_score") is not None else s["raw_score"]) + 0.5)


def _joint_ranges(traces, chg) -> list[dict]:
    """편집 흔적 구간 중 노이즈가 다른 구간과 겹치는 것(1초 여유). 위치는 더 정확한 편집 흔적 구간을 쓴다."""
    if not traces or not chg or traces.get("whole_video_converted"):
        return []
    a, b = chg["at_s"], chg.get("end_s") or 1e9
    return [r for r in traces.get("ranges") or [] if min(b, r["end_s"]) - max(a, r["start_s"]) > -1.0]


def _final_judgment(segs, raw, noise, traces):
    """게이팅: B5c ≥ 60 구간은 B5c 점수 그대로, 미만 구간은 보조 판단 모델(ml.fusion, 로지스틱 회귀) 점수.
    모델 원점수는 model_score에 남기고 raw_score·score는 최종 점수. 판단 모델 파일이 없으면 B5c 점수 그대로."""
    from ml.fusion import gated, load_params, segment_features
    p = load_params()
    if p is None:
        return None
    X = segment_features(len(segs), np.array([np.nan if v is None else v for v in raw], np.float32), noise, traces)
    final, use, contrib = gated(np.nan_to_num(raw, nan=100.0), X, p)
    for k, s in enumerate(segs):
        if s["raw_score"] is None or not use[k]:
            continue
        r = round(float(final[k]), 2)
        s["raw_score"], s["score"] = r, int(r + 0.5)
        s["level"] = _level(s["score"])
        s["decided_by"] = "fusion"
    return X, contrib, final


def _in_joint(traces, chg, s) -> bool:
    return any(s["start_s"] < r["end_s"] - 1e-6 and s["end_s"] > r["start_s"] + 1e-6 for r in _joint_ranges(traces, chg))


def _in_noise(chg, s) -> bool:
    if not chg:
        return False
    end = chg.get("end_s")
    return s["start_s"] >= chg["at_s"] - 1e-6 and (end is None or s["start_s"] < end - 1e-6)


def _trace_for(traces: dict | None, seg: dict) -> dict | None:
    if not traces:
        return None
    for r in traces["ranges"]:
        if r["start_s"] < seg["end_s"] and seg["start_s"] < r["end_s"]:
            return r
    return None


MODEL_TRAIN = {
    "B5c": "최신 생성기 16종(Kling, Sora, Luma, Gen-3, Jimeng, Vidu, Pika, HunyuanVideo 등) 영상과 고화질·일반 화질 실제 영상",
    "B5": "최신 생성기 16종(Kling, Sora, Luma, Gen-3, Jimeng, Vidu, Pika, HunyuanVideo 등) 영상과 고화질·일반 화질 실제 영상",
    "B4": "2023~24년 생성기 10종과 Wan 2.1, 다양한 실제 영상",
    "B3p": "2023~24년 생성기 10종과 Kinetics 실제 영상",
}


def _model_note(model_id: str) -> str:
    key = model_id.split("_")[0]
    note = f"{key} 모델은 {MODEL_TRAIN[key]}을 구분하도록 학습했습니다." if key in MODEL_TRAIN else ""
    st = _model_stats(key)
    if st:
        note += (f" 학습에 쓰지 않은 최신 시험 영상에서 실제 영상을 80점 이상으로 잘못 본 비율은 {st['real_fpr@80'] * 100:.1f}%, "
                 f"AUROC는 {st['auroc']:.3f}입니다(같은 설정 seed 3개 평균, reports/results/modern_compare.json).")
    return note


LEVEL_KO = {"high": "높음(80점 이상)", "elevated": "주의(60~79점)", "uncertain": "불확실(30~59점)", "low": "낮음(30점 미만)"}


def _heat_desc(hm: np.ndarray) -> dict | None:
    """7×7 패치 가림 결과에서 점수를 가장 많이 떨어뜨린 영역의 위치·넓이."""
    pos = np.clip(hm, 0, None)
    if pos.max() <= 1e-6:
        return None
    sel = pos >= 0.5 * pos.max()
    ys, xs = np.nonzero(sel)
    g = hm.shape[0]
    cy, cx = ys.mean() / (g - 1), xs.mean() / (g - 1)
    vert = "위쪽" if cy < 1 / 3 else "가운데" if cy < 2 / 3 else "아래쪽"
    hori = "왼쪽" if cx < 1 / 3 else "가운데" if cx < 2 / 3 else "오른쪽"
    where = "화면 가운데" if vert == hori == "가운데" else f"화면 {vert if vert != '가운데' else ''} {hori if hori != '가운데' else ''}".replace("  ", " ").strip()
    return {"where": where, "area": float(sel.mean()), "drop": float(pos.max())}


def _details(s, segs, model_id, items, heat, traces, tr, noise=None, fusion=None) -> list[dict]:
    """근거 화면 항목. group: final(최종 점수가 어떻게 정해졌나) / model(B5c 점수의 근거) / measure(영상 측정: 편집 이상 징후)."""
    out = []
    ms = _ms(s)
    # [최종 점수]
    if s.get("decided_by") == "fusion" and fusion is not None:
        from ml.fusion import explain
        X, contrib, final = fusion
        k = int(s["id"][1:])
        out.append({"group": "final", "title": "판단 경로",
                    "text": f"B5c 모델 점수가 {ms}점으로 60점 미만이라, 최종 점수는 보조 판단 모델(로지스틱 회귀)이 "
                            f"B5c 점수와 노이즈·반복 프레임 측정값 8개를 함께 보고 정한 {s['score']}점입니다."})
        out.append({"group": "final", "title": "보조 판단 모델의 항목별 기여", "text": explain(X[k], contrib[k], final[k], ms)})
    else:
        out.append({"group": "final", "title": "판단 경로",
                    "text": f"B5c 모델 점수가 {ms}점으로 60점 이상이라, B5c 점수를 최종 점수로 그대로 씁니다."})
    # [B5c 모델 판단 근거]
    scope = (f" {'기여 프레임·히트맵을 포함한 ' if items else ''}이 묶음은 B5c 점수({ms}점)가 어떻게 나왔는지만 설명합니다. "
             f"이 구간의 최종 점수({s['score']}점)는 보조 판단 모델이 정했으므로, 최종 점수의 근거는 '최종 점수' 묶음을 보세요."
             if s.get("decided_by") == "fusion" else "")
    out.append({"group": "model", "title": "B5c 점수 해석",
                "text": f"{s['start_s']:.0f}~{s['end_s']:.0f}초 구간의 B5c 모델 점수는 {ms}점, "
                        f"{LEVEL_KO.get(_level(ms), '')}입니다. 이 구간을 가운데 둔 2초(8프레임)를 함께 보고 계산합니다. "
                        f"{_model_note(model_id)}{scope}"})
    if items:
        big = max(abs(i["delta_score"]) for i in items)
        lines = [f"{i['time_s']:.2f}초 프레임을 빼면 B5c 점수 {'−' if i['delta_score'] > 0 else '+'}{abs(i['delta_score']):.1f}점"
                 for i in items]
        if big < 1:
            why = ("어느 프레임 하나를 빼도 B5c 점수가 거의 변하지 않습니다. 특정 순간이 아니라 2초 동안 계속 나타나는 "
                   "특징(움직임, 질감, 화면 전체 분위기)으로 판단했다는 뜻입니다.")
        elif big < 5:
            why = "이 프레임들이 B5c 판단에 조금 기여했지만, 점수 대부분은 창 전체에서 나왔습니다."
        else:
            why = "이 프레임이 B5c 판단을 크게 좌우했습니다. 이 순간의 화면 내용을 직접 확인해 보세요."
        out.append({"group": "model", "title": "기여 프레임 (B5c 기준)", "text": ", ".join(lines) + ". " + why})
    if heat:
        out.append({"group": "model", "title": "히트맵 영역 (B5c 기준)",
                    "text": f"가장 많이 기여한 프레임을 7×7 칸으로 나눠 한 칸씩 회색으로 가려 봤습니다. {heat['where']} "
                            f"영역(화면의 약 {heat['area'] * 100:.0f}%)을 가렸을 때 B5c 점수가 가장 많이 떨어졌습니다"
                            f"(최대 {heat['drop']:.1f}점). "
                            + ("B5c 모델이 이 영역의 형태나 질감을 보고 판단했다는 뜻입니다." if heat["drop"] >= 1 else
                               "다만 떨어진 폭이 1점 미만으로 작아서, 특정 영역보다 화면 전체의 특징으로 판단했을 가능성이 큽니다.")})
    k = int(s["id"][1:])
    run_a, run_b = k, k
    while run_a > 0 and (segs[run_a - 1]["score"] or 0) >= 60:
        run_a -= 1
    while run_b + 1 < len(segs) and (segs[run_b + 1]["score"] or 0) >= 60:
        run_b += 1
    nb = [segs[i] for i in (k - 1, k + 1) if 0 <= i < len(segs) and segs[i]["score"] is not None]
    ctx = "앞뒤 구간 점수는 " + ", ".join(f"{x['start_s']:.0f}초 {x['score']}점" for x in nb) + "입니다. " if nb else ""
    if s["score"] >= 60 and run_b > run_a:
        ctx += (f"60점 이상이 {segs[run_a]['start_s']:.0f}~{segs[run_b]['end_s']:.0f}초까지 "
                f"{run_b - run_a + 1}초 동안 이어집니다. 짧게 튄 점수보다 이어진 구간이 더 믿을 만합니다.")
    elif s["score"] >= 60:
        ctx += "높은 점수가 이 1초에만 있습니다. 장면 전환이나 순간적인 흔들림 때문일 수 있어 단독으로는 약한 근거입니다."
    if ctx:
        out.append({"group": "final", "title": "주변 구간 (최종 점수)", "text": ctx})
    if traces is not None:
        if tr:
            out.append({"group": "measure", "title": "편집 흔적",
                        "text": f"{tr['start_s']:.0f}~{tr['end_s']:.0f}초에서 원본 프레임이 반복됩니다(초당 {tr['dups_per_s']:.1f}개, "
                                f"영상의 나머지 구간은 초당 {tr['outside_per_s']:.1f}개). 프레임레이트가 다른 영상(예: 25fps AI 클립)을 "
                                f"{traces['native_fps']:.0f}fps 영상에 이어 붙이면 편집기가 빈 프레임을 앞 프레임으로 채우는데, "
                                "그 흔적입니다. AI 생성의 직접 증거는 아니지만 이 구간이 다른 출처에서 왔을 가능성이 큽니다."})
        elif traces.get("whole_video_converted"):
            out.append({"group": "measure", "title": "편집 흔적",
                        "text": f"영상 전체에서 원본 프레임이 일정하게 반복됩니다(초당 약 {traces['whole_dups_per_s']:.0f}개). "
                                "다른 프레임레이트로 만든 영상을 통째로 변환한 흔적입니다. 영상 전체가 한 출처라 이어 붙인 경계는 "
                                "아니며, 이것만으로 AI 여부를 판단할 수는 없습니다."})
        else:
            out.append({"group": "measure", "title": "편집 흔적",
                        "text": "이 구간에서는 반복 프레임이 발견되지 않았습니다. 같은 프레임레이트로 만든 영상을 이어 붙였다면 "
                                "이 방법으로는 경계가 드러나지 않습니다."})
    chg = (noise or {}).get("change")
    st = _measure_stats()
    if _in_noise(chg, s):
        how = "매끈합니다" if chg["ratio"] < 1 else "거칩니다"
        end = chg.get("end_s")
        n_s = len(noise.get("noise_per_s") or [])
        if chg["at_s"] <= 0:
            where = f"영상 처음부터 {end:.0f}초까지"
        elif end is None or end >= n_s:
            where = f"{chg['at_s']:.0f}초부터 끝까지"
        else:
            where = f"{chg['at_s']:.0f}~{end:.0f}초"
        out.append({"group": "measure", "title": "노이즈 일관성 (참고)",
                    "text": f"{where} 화면의 미세한 노이즈가 영상의 나머지 부분보다 {chg['ratio']:.2f}배로 {how}"
                            f"(나머지 {chg['before']:.3f} → 이 구간 {chg['after']:.3f}). 같은 카메라로 이어 찍은 영상은 노이즈 "
                            "수준이 크게 바뀌지 않는데, 실제 촬영본의 앞·뒤·중간에 AI 영상을 끼워 넣으면 그 부분은 생성기가 "
                            "노이즈를 새로 그리기 때문에 수준이 갑자기 달라집니다. 다만 조명이 바뀌거나 휴대폰이 자동으로 "
                            "노이즈를 지우면 실제 영상에서도 생길 수 있어서"
                            + (f"(실제 촬영 영상 {st['n']}개 중 {st['noise']}개, {st['noise_pct']:.0f}%)" if st else "")
                            + " 참고 근거로만 봐 주세요."})
    if _in_joint(traces, chg, s):
        out.append({"group": "measure", "title": "두 측정의 일치",
                    "text": "서로 다른 방식으로 계산한 두 측정(편집 흔적: 반복 프레임, 노이즈 일관성: 미세 노이즈 수준)이 이 구간을 "
                            "함께 가리킵니다."
                            + (f" 실제 촬영 영상 {st['n']}개에서 두 측정이 같은 구간에서 함께 나온 경우는 {st['joint']}개"
                               f"({st['joint_pct']:.1f}%)였습니다. 이 값은 그 표본에서 두 신호가 함께 나온 빈도이며, 이 구간이 AI일 "
                               "확률을 뜻하지 않습니다." if st else "")
                            + " 두 측정은 독립성이 검증되지 않았고, 압축·편집 방식이 둘 다에 영향을 줄 수 있습니다. 실제 촬영본에 "
                            "같은 장면으로 이어지는 AI 영상을 붙이면 화면 생김새로 판단하는 B5c 점수는 낮게 나올 수 있어, "
                            "편집 이상 징후로 따로 보여 줍니다."})
    elif noise is not None and noise.get("noise_per_s"):
        if not chg:
            out.append({"group": "measure", "title": "노이즈 일관성 (참고)",
                        "text": "영상 전체에서 미세한 노이즈 수준이 크게 바뀌는 지점이 없습니다. 같은 카메라·같은 처리로 "
                                "이어진 영상과 일치합니다."})
    return out
