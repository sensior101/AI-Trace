"""측정 근거(노이즈 일관성·편집 흔적)가 실제 촬영 영상에서 얼마나 잘못 걸리는지, 실전 사례에서는 어디를 가리키는지 잰다.

실제 영상: 휴대폰 촬영 전부, OpenVid-HD 앞 110개, GenBuster 실제 앞 70개(원본 해상도·원본 fps).
실전 사례: AITRACE_DATA/eval_cases/cases.json 의 car, dog, underwater(AI·REAL), jindo.
'두 측정 일치' = 편집 흔적 구간과 노이즈가 다른 구간이 겹침(1초 여유, ml.infer._joint_ranges 와 같은 기준).

    uv run python -m ml.measure_check     # → reports/results/measure_fp.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.common import DATA, RAW

REPO = Path(__file__).resolve().parents[1]
CACHE = DATA / "fusion" / "measure_cache.json"
CASE_NAME = {"car": "차 영상 (0~3초 실제, 3초부터 AI 연장)", "dog": "강아지 영상 (0~12.9초 실제, 이후 AI 연장)",
             "underwater": "수중 효과 영상 (전체 AI 변환)", "underwater_real": "수중 효과 원본 (실제)", "jindo": "진돗개 (전체 AI)"}


def items():
    out = []
    lst = json.loads((DATA / "eval_cases" / "cases.json").read_text(encoding="utf-8"))
    for c in lst:
        base = lambda p: Path(p) if Path(p).is_absolute() else DATA / "eval_cases" / p  # noqa: E731
        if c["id"] in ("car", "dog", "underwater", "jindo"):
            out.append((f"case:{c['id']}", base(c["path"])))
        if c["id"] == "underwater" and c.get("pair_real"):
            out.append(("case:underwater_real", base(c["pair_real"])))
    out += [("phone", p) for p in sorted((RAW / "phone").glob("*"))]
    out += [("openvid", p) for p in sorted((RAW / "modern_bench" / "openvid_hd").glob("*.mp4"))[:110]]
    out += [("genbuster", p) for p in sorted((RAW / "modern_bench" / "genbuster_real").glob("*.mp4"))[:70]]
    return out


def main():
    from ml.consistency import detect_from, per_second
    from ml.edit_traces import detect as trace_detect
    from ml.infer import _joint_ranges
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    res = {"설명": ("noise = 노이즈가 영상 나머지와 2배 이상 다른 구간 검출, trace = 편집 흔적(반복 프레임) 구간 검출, "
                  "joint = 두 측정이 같은 구간을 가리킴. 실제 영상 그룹의 값은 잘못 걸린 영상 수."), "실제 영상": {}, "실전 사례": {}}
    for k, (g, p) in enumerate(items()):
        key = str(p)
        if key not in cache:
            try:
                sec, _ = per_second(p)
                tr = trace_detect(p)
                cache[key] = {"sec": [None if v != v else float(v) for v in sec], "ranges": tr["ranges"],
                              "whole": tr["whole_video_converted"]}
            except Exception as e:  # noqa: BLE001
                print("건너뜀", p.name, e)
                continue
            if k % 20 == 0:
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                CACHE.write_text(json.dumps(cache), encoding="utf-8")
        c = cache[key]
        nz = detect_from(np.array([np.nan if v is None else v for v in c["sec"]], float))
        chg = nz["change"]
        joint = _joint_ranges({"ranges": c["ranges"], "whole_video_converted": c["whole"]}, chg)
        if g.startswith("case:"):
            res["실전 사례"][CASE_NAME[g[5:]]] = {
                "노이즈 변화 구간": None if not chg else [chg["at_s"], chg["end_s"], round(chg["ratio"], 3)],
                "편집 흔적 구간": [[r["start_s"], r["end_s"]] for r in c["ranges"]],
                "영상 전체 fps 변환": c["whole"], "두 측정 일치": [[r["start_s"], r["end_s"]] for r in joint]}
        else:
            r = res["실제 영상"].setdefault(g, {"n": 0, "noise": 0, "trace": 0, "joint": 0})
            r["n"] += 1
            r["noise"] += chg is not None
            r["trace"] += bool(c["ranges"])
            r["joint"] += bool(joint)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    tot = {k: sum(v[k] for v in res["실제 영상"].values()) for k in ("n", "noise", "trace", "joint")}
    res["실제 영상"]["합계"] = tot
    (REPO / "reports" / "results" / "measure_fp.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                                  encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
