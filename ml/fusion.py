"""최종 판단: 1초 구간마다 모듈별 수치를 모아 로지스틱 회귀로 최종 AI 의심 점수를 낸다.

입력(구간마다 8개)
  A. b5c          B5c 점수 / 100 (화면 생김새로 본 AI 의심)
  C. noise_dev    이 구간 노이즈와 영상 나머지 노이즈의 차이 |log 배율|
     noise_bnd    영상 안에서 노이즈가 가장 뚜렷하게 바뀌는 경계까지 거리(초, 최대 5) — 경계 근처일수록 작다
     noise_sep    그 변화가 영상 전체에서 얼마나 뚜렷한가(변화폭 / 구간 안 흔들림, 최대 10) × 경계 근처 여부
  D. dup_density  이 구간의 반복 프레임 수(초당)
     dup_ratio    log(1+이 구간 반복) − log(1+나머지 평균 반복)
     trace_bnd    편집 흔적 구간까지 거리(초, 안이면 0, 없으면 5)
     fps_conv     영상 전체가 fps 변환된 영상인가(0/1)
게이팅: B5c 점수가 GATE(60) 이상이면 B5c 점수를 그대로 쓰고, 미만인 구간만 회귀 점수 100 × sigmoid(w·표준화(x) + b)를 쓴다.
회귀는 B5c < 60 구간만으로 학습한다(B5c가 놓친 구간 전용, AI 구간 가중치 w=3). 가중치는 models/fusion.json (ml.fusion train_gate).
측정 항목 7개의 기여에는 aux_scale(0.3)을 곱한다 — B5c가 주 판단, 측정은 보조(실전 웹캠 오탐 때문에 낮춤).
근거: 항목별 기여 = w_i × 표준화된 x_i (로짓 단위) → 문장으로 바꿔 보여 준다.

    uv run python -m ml.fusion train        # 스태킹(전 구간 학습) 비교용 → reports/results/fusion.json
    uv run python -m ml.fusion train_gate   # 게이팅용 회귀(웹 사용), w 비교·실전 사례 → models/fusion.json, reports/results/fusion_gate.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PARAMS = REPO / "models" / "fusion.json"
FEATURES = ["b5c", "noise_dev", "noise_bnd", "noise_sep", "dup_density", "dup_ratio", "trace_bnd", "fps_conv"]
FEATURE_KO = {"b5c": "B5c 모델 점수", "noise_dev": "구간 노이즈 차이", "noise_bnd": "노이즈 변화 경계와의 거리",
              "noise_sep": "노이즈 변화의 뚜렷함", "dup_density": "반복 프레임 밀도", "dup_ratio": "반복 프레임 배율",
              "trace_bnd": "편집 흔적과의 거리", "fps_conv": "영상 전체 fps 변환"}
CAP = 5.0


def _bnd_dist(center: float, bounds: list[float]) -> float:
    return min([abs(center - b) for b in bounds] + [CAP])


def segment_features(n: int, b5c: np.ndarray, noise: dict | None, traces: dict | None) -> np.ndarray:
    """구간 수 n, B5c 점수(0~100, nan 가능), consistency.detect 결과, edit_traces.detect 결과 → [n, 8]."""
    X = np.zeros((n, len(FEATURES)), np.float32)
    X[:, 0] = np.nan_to_num(np.asarray(b5c, np.float32)[:n], nan=0.0) / 100.0
    # C. 노이즈
    sec = np.array([np.nan if v is None else v for v in (noise or {}).get("noise_per_s") or []], np.float64)
    if len(sec):
        lv = np.log(np.clip(sec, 0.01, None))
        best = (noise or {}).get("best")
        bounds = []
        if best:
            bounds = [b for b in (best["at_s"], best["end_s"]) if 0 < b < len(sec)]
        for k in range(n):
            if k < len(lv) and not np.isnan(lv[k]):
                rest = np.delete(lv, k)
                rest = rest[~np.isnan(rest)]
                if len(rest):
                    X[k, 1] = abs(lv[k] - np.median(rest))
            d = _bnd_dist(k + 0.5, bounds)
            X[k, 2] = d
            if best and d < 1.5:
                X[k, 3] = min(float(best["sep"]), 10.0)
    else:
        X[:, 2] = CAP
    # D. 편집 흔적
    per = (traces or {}).get("per_second") or []
    dups = np.array([x["dups"] for x in per], np.float64)
    ranges = (traces or {}).get("ranges") or []
    for k in range(n):
        if k < len(dups):
            X[k, 4] = dups[k]
            rest = np.delete(dups, k)
            X[k, 5] = np.log1p(dups[k]) - np.log1p(rest.mean() if len(rest) else 0.0)
        inside = any(r["start_s"] <= k < r["end_s"] for r in ranges)
        X[k, 6] = 0.0 if inside else _bnd_dist(k + 0.5, [b for r in ranges for b in (r["start_s"], r["end_s"])])
    X[:, 7] = float(bool((traces or {}).get("whole_video_converted")))
    return X


def load_params(path: Path = PARAMS) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def score(X: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """→ (최종 점수 0~100 [n], 항목별 기여(로짓) [n, 8])."""
    z = (X - np.array(p["mean"])) / np.array(p["std"])
    contrib = z * np.array(p["coef"])
    contrib[:, 1:] *= p.get("aux_scale", 1.0)   # 측정 항목(B5c 외 7개) 비중을 낮춘다 — B5c 주 판단, 측정은 보조
    logit = contrib.sum(1) + p["intercept"]
    return 100.0 / (1.0 + np.exp(-logit)), contrib


def gated(model_score: np.ndarray, X: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (최종 점수, 회귀 사용 여부, 항목별 기여)."""
    f, contrib = score(X, p)
    use = np.asarray(model_score) < p.get("gate", 60.0)
    return np.where(use, f, model_score), use, contrib


def _value_text(name: str, v: float) -> str:
    """입력값을 사람이 읽는 단위로. 로그로 계산한 항목은 실제 배수로 되돌려 보여 준다."""
    if name == "b5c":
        return f"{v * 100:.0f}점"
    if name == "noise_dev":   # |log(이 구간 노이즈 / 나머지 중앙값)|
        return f"나머지와 {np.exp(v):.1f}배 차이"
    if name == "dup_ratio":   # log(1+이 구간 반복) − log(1+나머지 평균 반복)
        return f"나머지 구간 대비 약 {np.exp(v):.1f}배"
    if name in ("noise_bnd", "trace_bnd"):
        return f"{v:.1f}초" if v < CAP else f"{CAP:.0f}초 이상"
    if name == "noise_sep":
        return f"{v:.1f}"
    if name == "dup_density":
        return f"초당 {v:.0f}개"
    return "예" if v else "아니요"


def explain(x: np.ndarray, contrib: np.ndarray, final: float, model_score: float) -> str:
    """구간 하나의 항목별 기여를 문장으로. 기여 = 가중치 × 표준화한 입력값(로짓 단위)."""
    order = np.argsort(-np.abs(contrib))[:4]
    parts = [f"{FEATURE_KO[FEATURES[i]]}({_value_text(FEATURES[i], float(x[i]))}) {'점수를 올림' if contrib[i] > 0 else '점수를 내림'}"
             for i in order if abs(contrib[i]) >= 0.05]
    return ("영향이 큰 순서: " + (", ".join(parts) if parts else "뚜렷한 항목 없음") + ". "
            "각 항목의 영향은 학습된 가중치 × 입력값(학습 데이터 평균 대비)입니다. 가중치는 실제 영상과 AI를 이어 붙인 합성 영상으로 "
            "학습했으며, 거리 항목은 학습 데이터의 특성상 경계에서 멀수록 점수를 올리는 쪽으로 학습됐습니다.")


# ---------------- 학습 ----------------

def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    from data.common import DATA
    d = np.load(DATA / "fusion" / "features.npz", allow_pickle=True)
    X, y, grp, kind, vid = d["X"], d["y"], d["group"], d["kind"], d["video"]
    ok = ~np.isnan(X).any(1)
    X, y, grp, kind, vid = X[ok], y[ok], grp[ok], kind[ok], vid[ok]

    def fit(Xtr, ytr):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit((Xtr - mu) / sd, ytr)
        return {"mean": mu.tolist(), "std": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0])}

    # 원본 단위 교차검증(같은 원본에서 나온 영상은 한쪽에만)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, grp):
        p = fit(X[tr], y[tr])
        oof[te] = score(X[te], p)[0]
    b5c = X[:, 0] * 100

    def report(s, th):
        out = {"auroc": round(float(roc_auc_score(y, s)), 3)}
        for k in sorted(set(kind)):
            m = kind == k
            pos, neg = m & (y == 1), m & (y == 0)
            out[k] = {"ai_recall": round(float((s[pos] >= th).mean()), 3) if pos.any() else None,
                      "real_fpr": round(float((s[neg] >= th).mean()), 3) if neg.any() else None,
                      "n_seg": int(m.sum())}
        return out

    res = {"features": FEATURES, "n_segments": int(len(y)), "n_videos": int(len(set(vid))),
           "B5c 단독 (60점)": report(b5c, 60), "판단 모델 (60점, 교차검증)": report(oof, 60),
           "판단 모델 (80점, 교차검증)": report(oof, 80)}
    final = fit(X, y)
    final["features"] = FEATURES
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps(final, indent=1), encoding="utf-8")
    res["coef"] = dict(zip(FEATURES, [round(c, 3) for c in final["coef"]]))
    out = REPO / "reports" / "results" / "fusion.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


POS_WEIGHT = 3.0   # AI 구간 가중치. 1~12를 비교해 실제 원본 오탐을 B5c 수준(+0.5%p)으로 두면서 검출이 가장 큰 값(sweep 결과)
SWEEP_W = [1, 2, 3, 5, 8, 12]
AUX_SCALE = 0.3    # 측정 항목 기여 배율. 1.0/0.5/0.3/0.2/0 비교 — 실전 웹캠 오탐(91점)을 노랑(44점)으로 두는 값(reports/3_final_judgment.md 10절)
CASES = {"car": "차 영상 (직접 촬영 0~3초 + AI 연장)", "dog": "강아지 영상 (직접 촬영 + AI 연장)"}


def _gate_data():
    from data.common import DATA
    d = np.load(DATA / "fusion" / "features.npz", allow_pickle=True)
    return d["X"], d["y"], d["group"], d["kind"]


def _fit_gate(Xtr, ytr, w, gate):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    m = LogisticRegression(C=1.0, class_weight={0: 1.0, 1: float(w)}, max_iter=5000).fit((Xtr - mu) / sd, ytr)
    return {"mean": mu.tolist(), "std": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
            "gate": gate, "pos_weight": float(w), "features": FEATURES}


def _rep(s, y, kind, th):
    out = {}
    for k in sorted(set(kind)):
        m = kind == k
        pos, neg = m & (y == 1), m & (y == 0)
        out[k] = round(float((s[pos] >= th).mean()), 3) if pos.any() else round(float((s[neg] >= th).mean()), 3)
    return out


def _cases():
    """실전 사례(학습에 쓰지 않음)의 1초 B5c 점수와 측정 수치. 경로는 AITRACE_DATA/eval_cases/cases.json."""
    import av
    from data.common import DATA
    from data.fusion_data import b5c_scorer
    from ml.consistency import detect as noise_detect
    from ml.edit_traces import detect as trace_detect
    lst = json.loads((DATA / "eval_cases" / "cases.json").read_text(encoding="utf-8"))
    run, out = b5c_scorer(), {}
    for c in lst:
        if c["id"] not in CASES:
            continue
        path = Path(c["path"]) if Path(c["path"]).is_absolute() else DATA / "eval_cases" / c["path"]
        with av.open(str(path)) as v:
            dur = float(v.duration) / 1e6
        s = run(path, dur)
        out[c["id"]] = (s, segment_features(len(s), s, noise_detect(path), trace_detect(path)), c["ai_intervals"][0][0])
    return out


def train_gate(gate: float = 60.0):
    """게이팅용 회귀: B5c < gate 구간만으로 학습. AI 구간 가중치 SWEEP_W를 비교(원본 단위 5겹 교차검증 + 실전 사례)하고,
    POS_WEIGHT로 학습한 가중치를 models/fusion.json에 저장한다."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X, y, grp, kind = _gate_data()
    b = X[:, 0] * 100
    cases = _cases()
    res = {"설명": ("ai_* = AI 구간 검출률, real* = 실제 구간 오탐률. 원본 단위 5겹 교차검증(같은 원본에서 나온 영상은 한쪽에만). "
                  "실전 사례는 학습에 쓰지 않았다. w = AI 구간 가중치(클수록 적극적)."),
           "n_segments": int(len(y)), "n_segments_by_kind": {k: int(v) for k, v in zip(*np.unique(kind, return_counts=True))},
           "B5c 단독": {"AUROC": round(float(roc_auc_score(y, b)), 3), "60점": _rep(b, y, kind, 60), "80점": _rep(b, y, kind, 80),
                      "실전": {CASES[k]: {"실제 구간": [int(v) for v in s[:int(t)]], "AI 구간": [int(v) for v in s[int(t):]]}
                             for k, (s, _, t) in cases.items()}},
           "sweep": {}}
    for w in SWEEP_W:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, grp):
            tr = tr[b[tr] < gate]
            oof[te] = gated(b[te], X[te], _fit_gate(X[tr], y[tr], w, gate))[0]
        p = _fit_gate(X[b < gate], y[b < gate], w, gate)
        real = {}
        for k, (s, F, t) in cases.items():
            g = gated(s, F, p)[0]
            real[CASES[k]] = {"실제 구간": [int(v) for v in g[:int(t)]], "AI 구간": [int(v) for v in g[int(t):]]}
        res["sweep"][f"w={w:g}"] = {"AUROC": round(float(roc_auc_score(y, oof)), 3), "60점": _rep(oof, y, kind, 60),
                                    "80점": _rep(oof, y, kind, 80), "실전": real,
                                    "coef": dict(zip(FEATURES, [round(c, 3) for c in p["coef"]]))}
        print(f"w={w}", json.dumps(res["sweep"][f"w={w:g}"]["60점"], ensure_ascii=False), flush=True)
    final = _fit_gate(X[b < gate], y[b < gate], POS_WEIGHT, gate)
    final["aux_scale"] = AUX_SCALE
    res["선택"] = f"w={POS_WEIGHT:g}, aux_scale={AUX_SCALE:g}"
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps(final, indent=1), encoding="utf-8")
    (REPO / "reports" / "results" / "fusion_gate.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                                   encoding="utf-8")


if __name__ == "__main__":
    import sys
    {"train": train, "train_gate": train_gate}[sys.argv[1]]()
