"""데모·발표용 테스트 영상 세트를 만든다 → AITRACE_DATA/demo/ (영상 + 정답표.md)

모두 테스트 split(학습·검증에 쓰지 않은 원본)에서 고른다. 각 영상을 실제 모델로 분석해 정답과 함께 적는다.

    uv run python -m data.make_demo_videos
"""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

from data.common import DATA, MANIFEST, SOURCES_JSONL, read_jsonl
from data.render import render_mix

OUT = DATA / "demo"


def intervals(entry, label):
    out = []
    for p in sorted(entry["sources"], key=lambda p: p["start_s"]):
        if p["label"] != label:
            continue
        if out and abs(out[-1][1] - p["start_s"]) < 1e-6:
            out[-1][1] = p["end_s"]
        else:
            out.append([p["start_s"], p["end_s"]])
    return out


def fmt(iv):
    return ", ".join(f"{a:.1f}–{b:.1f}초" for a, b in iv) or "없음"


def main():
    rows = [r for r in read_jsonl(MANIFEST) if r["split"] == "test"]
    src = {s["source_id"]: s for s in read_jsonl(SOURCES_JSONL)}
    rng = random.Random(7)

    def pick(control, lo, hi, need_ai=None):
        c = [r for r in rows if r["control"] == control and lo <= r["duration_s"] <= hi]
        if need_ai:
            c = [r for r in c if len(intervals(r, 1)) >= need_ai]
        return rng.choice(sorted(c, key=lambda r: r["video_id"]))

    mix_a = next(r for r in rows if r["video_id"] == "test_mix_00936")
    plan = [
        ("01_혼합_AI구간많음.mp4", mix_a, 23, "실제·AI가 여러 번 번갈아 나오는 1분 영상(메인 데모)"),
        ("02_혼합_짧은영상.mp4", pick(None, 18, 30, 2), 23, "30초 안쪽 혼합 영상"),
        ("03_혼합_같은장르.mp4", pick("C4_genre_matched", 25, 50, 2), 23, "실제·AI가 같은 장르(내용이 비슷)라 더 어려운 경우"),
        ("04_실제영상만_컷있음.mp4", pick("C1_real_real", 25, 50), 23, "실제 영상끼리만 이어 붙임 → 거의 다 초록이어야 정상"),
        ("05_AI영상만_컷있음.mp4", pick("C2_ai_ai", 20, 45), 23, "AI 영상끼리만 이어 붙임 → 거의 다 빨강이어야 정상"),
        ("06_AI영상_한편.mp4", pick("C3_unedited", 3, 12) if any(
            r["control"] == "C3_unedited" and r["sources"][0]["label"] == 1 for r in rows) else None, 23, "편집 없는 AI 영상 한 편"),
        ("07_혼합_강한압축.mp4", mix_a, 35, "01과 같은 영상을 강하게 압축(CRF 35) → 압축에도 버티는지"),
    ]
    # 06은 무편집 AI를 정확히 고른다
    ai_unedited = [r for r in rows if r["control"] == "C3_unedited" and r["sources"][0]["label"] == 1]
    plan[5] = (plan[5][0], rng.choice(sorted(ai_unedited, key=lambda r: r["video_id"])), 23, plan[5][3])

    OUT.mkdir(parents=True, exist_ok=True)
    from ml.infer import predict
    L = ["# 데모 영상 정답표", "", "모두 **테스트 데이터**(모델이 학습할 때 본 적 없는 원본)로 만든 영상이다. "
         "실제 = Kinetics-400, AI = GenVideo 생성기. 오른쪽 열은 배포 모델(B3′)이 실제로 낸 결과.", "",
         "| 파일 | 설명 | 길이 | 정답 AI 구간 | 모델의 80점 이상 구간 |", "|---|---|---|---|---|"]
    for name, e, crf, desc in plan:
        path = render_mix(e, crf, OUT / name)
        with tempfile.TemporaryDirectory() as td:
            res = predict(path, Path(td))
        gens = sorted({src[p["id"]]["generator_id"] for p in e["sources"] if p["label"] == 1})
        L.append(f"| `{name}` | {desc}{' · 생성기: ' + ', '.join(gens) if gens else ''} | {e['duration_s']:.1f}초 | "
                 f"{fmt(intervals(e, 1))} | {fmt([(r['start_s'], r['end_s']) for r in res['high_ranges']])} |")
        print(f"[demo] {name} ({e['video_id']}, CRF {crf}) 완료", flush=True)
    L += ["", "- 01·07은 같은 영상이고 압축 강도만 다르다.",
          "- 점수는 1초 단위라 정답 경계와 최대 1초 정도 어긋날 수 있다.", ""]
    (OUT / "정답표.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[demo] → {OUT}")


if __name__ == "__main__":
    main()
