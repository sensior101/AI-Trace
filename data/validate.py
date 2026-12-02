"""데이터셋 전체 검사 + data/STATS.md 출력.

검사: 계약 스키마, 원본 존재·같은 split 사용, split 간 원본 교집합 0, splits/*.txt 일치,
      표본 렌더의 프레임 수와 조각 경계(각 조각 첫 프레임 = 원본의 해당 프레임) 정확성.

    uv run python -m data.validate --render-samples 8
"""
from __future__ import annotations

import argparse
import collections
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np

from data.common import DATA, FPS, MANIFEST, REPO, SOURCES_JSONL, SPLITS, read_jsonl
from tests.test_contracts import validate_manifest_entry, validate_source


def _frames(path: Path) -> list[np.ndarray]:
    import av
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24").astype(np.float32) for f in c.decode(video=0)]


def check_render(entry: dict, src_paths: dict[str, Path], tmp: Path) -> tuple[bool, str]:
    from data.render import render_mix
    out = render_mix(entry, None, tmp / f"{entry['video_id']}.mp4")
    fr = _frames(out)
    out.unlink(missing_ok=True)
    want = round(entry["duration_s"] * FPS)
    if len(fr) != want:
        return False, f"프레임 수 {len(fr)} != {want}"
    cache: dict[str, list] = {}
    for p in entry["sources"]:
        k = round(p["start_s"] * FPS)
        ref = cache.setdefault(p["id"], _frames(src_paths[p["id"]]))[round(p["src_start_s"] * FPS)]
        d = [float(np.abs(fr[j] - ref).mean()) if 0 <= j < len(fr) else 1e9 for j in (k - 1, k, k + 1)]
        if int(np.argmin(d)) != 1:
            return False, f"경계 어긋남 {p['id']} t={p['start_s']} diffs={[round(x, 1) for x in d]}"
    return True, f"{want}프레임, 경계 {len(entry['sources'])}개 정확"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-samples", type=int, default=8)
    args = ap.parse_args()
    errors: list[str] = []

    sources = read_jsonl(SOURCES_JSONL)
    for s in sources:
        try:
            validate_source(s)
        except Exception as e:  # noqa: BLE001
            errors.append(f"source {s.get('source_id')}: {e}")
        if not (DATA / s["path"]).exists():
            errors.append(f"원본 파일 없음: {s['path']}")
    src_by_id = {s["source_id"]: s for s in sources}
    split_ids = collections.defaultdict(set)
    for s in sources:
        split_ids[s["split"]].add(s["source_id"])
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_ids[a] & split_ids[b]:
            errors.append(f"원본 split 교집합 {a}/{b}: {len(split_ids[a] & split_ids[b])}")

    rows = read_jsonl(MANIFEST)
    for r in rows:
        try:
            validate_manifest_entry(r)
        except Exception as e:  # noqa: BLE001
            errors.append(f"manifest {r['video_id']}: {e}")
        for p in r["sources"]:
            s = src_by_id.get(p["id"])
            if s is None:
                errors.append(f"{r['video_id']}: 없는 원본 {p['id']}")
            elif s["split"] != r["split"]:
                errors.append(f"{r['video_id']}: 다른 split 원본 {p['id']} ({s['split']})")
            elif p["src_start_s"] + (p["end_s"] - p["start_s"]) > s["duration_s"] + 1e-6:
                errors.append(f"{r['video_id']}: 원본 길이 초과 {p['id']}")
    for split in ("train", "val", "test"):
        f = SPLITS / f"{split}.txt"
        listed = set(f.read_text(encoding="utf-8").split()) if f.exists() else set()
        actual = {r["video_id"] for r in rows if r["split"] == split}
        if listed != actual:
            errors.append(f"splits/{split}.txt 불일치 ({len(listed)} vs {len(actual)})")

    render_log = []
    if args.render_samples:
        rng = random.Random(0)
        paths = {k: DATA / v["path"] for k, v in src_by_id.items()}
        with tempfile.TemporaryDirectory() as td:
            for e in rng.sample(rows, min(args.render_samples, len(rows))):
                ok, msg = check_render(e, paths, Path(td))
                render_log.append(f"- {'통과' if ok else '실패'} `{e['video_id']}`: {msg}")
                if not ok:
                    errors.append(f"렌더 {e['video_id']}: {msg}")

    write_stats(sources, rows, render_log)
    if errors:
        print(f"오류 {len(errors)}개:")
        for e in errors[:30]:
            print(" ", e)
        sys.exit(1)
    print(f"검사 통과: 원본 {len(sources)}, 혼합 {len(rows)}, 렌더 표본 {len(render_log)} → data/STATS.md")


def write_stats(sources, rows, render_log):
    L = ["# 데이터셋 통계", "", "`uv run python -m data.validate`가 생성한다. 손으로 고치지 않는다.", ""]
    L += ["## 원본", "", "| split | 실제 | AI |", "|---|---|---|"]
    for sp in ("train", "val", "test"):
        L.append(f"| {sp} | {sum(1 for s in sources if s['split'] == sp and s['label'] == 0)} | "
                 f"{sum(1 for s in sources if s['split'] == sp and s['label'] == 1)} |")
    gens = collections.Counter(s["generator_id"] for s in sources if s["label"] == 1)
    L += ["", "생성기별 AI 원본: " + ", ".join(f"{g} {n}" for g, n in sorted(gens.items())), ""]
    gen_l = collections.defaultdict(collections.Counter)
    for s in sources:
        gen_l[s["label"]][s["genre"]] += 1
    L += ["장르(CLIP zero-shot): 실제 " + ", ".join(f"{g} {n}" for g, n in gen_l[0].most_common())
          + " / AI " + ", ".join(f"{g} {n}" for g, n in gen_l[1].most_common()), ""]

    L += ["## 혼합 영상", "", "| split | 일반 | C1 실제+실제 | C2 AI+AI | C3 무편집 | C4 같은 장르 | 합계 |", "|---|---|---|---|---|---|---|"]
    for sp in ("train", "val", "test"):
        c = collections.Counter(r["control"] for r in rows if r["split"] == sp)
        L.append(f"| {sp} | {c[None]} | {c['C1_real_real']} | {c['C2_ai_ai']} | {c['C3_unedited']} | "
                 f"{c['C4_genre_matched']} | {sum(c.values())} |")
    durs = [r["duration_s"] for r in rows]
    ai_sec = sum(p["end_s"] - p["start_s"] for r in rows for p in r["sources"] if p["label"] == 1)
    mix = [r for r in rows if r["control"] in (None, "C4_genre_matched")]
    rl = [p["end_s"] - p["start_s"] for r in mix for p in r["sources"] if p["label"] == 0]
    al = [p["end_s"] - p["start_s"] for r in mix for p in r["sources"] if p["label"] == 1]
    L += ["", f"- 길이: 평균 {st.mean(durs):.1f}s, 최소 {min(durs):.1f}s, 최대 {max(durs):.1f}s, 총 {sum(durs) / 3600:.2f}시간",
          f"- AI 시간 비율(전체): {ai_sec / sum(durs):.3f}",
          f"- 일반·C4 혼합의 조각 길이 중앙값: 실제 {st.median(rl):.2f}s / AI {st.median(al):.2f}s "
          f"(평균 {st.mean(rl):.2f} / {st.mean(al):.2f}) — 편집 리듬이 단서가 되지 않게 맞춤"]
    # AI 구간이 영상 어디에 놓이는지 (앞/중간/뒤 1/3)
    pos = collections.Counter()
    for r in mix:
        for p in r["sources"]:
            if p["label"] == 1:
                mid = (p["start_s"] + p["end_s"]) / 2 / r["duration_s"]
                pos["앞" if mid < 1 / 3 else "중간" if mid < 2 / 3 else "뒤"] += p["end_s"] - p["start_s"]
    tot = sum(pos.values())
    L += [f"- AI 구간 위치(시간 비중): 앞 {pos['앞'] / tot:.2f} · 중간 {pos['중간'] / tot:.2f} · 뒤 {pos['뒤'] / tot:.2f}", ""]
    L += ["## 렌더 표본 검사", "", *render_log, ""]
    (REPO / "data" / "STATS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
