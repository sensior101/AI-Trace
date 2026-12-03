"""3차 데이터: 최신 생성기만으로 학습 세트를 만든다 (옛 생성기·저화질 실제는 학습에서 뺀다).

- 원본: AIGVDBench 2024~25 생성기 16종 + 직접 생성 Wan 2.1 (AI),
        OpenVid-HD·GenBuster 실제 + 휴대폰 촬영 (실제).
  실제 쪽을 고화질(OpenVid-HD)과 일반 화질(GenBuster)로 섞어 화질 차이가 정답 단서가 되지 않게 한다
  (Real Data Lies, ICML 2026의 품질 정렬).
- split: 원칙 3차 측정에 쓴 영상(ml.principles2.groups_modern 선택) 중 실제 전부와 AI 생성기당 10개를 test로 고정한다.
  나머지는 85% train / 15% val. 2차에서 넣은 Wan 2.1·휴대폰은 기존 split을 유지하므로 모델 비교에서 뺀다.
- 기존 sources·manifest 행은 그대로 둔다. 혼합 영상 video_id를 "v3_"로 시작해
  학습 때 v3만 골라 쓴다(ml.train --model B5).

    uv run python -m data.modern_sources --n 1200
"""
from __future__ import annotations

import argparse
import collections
import random

from data.common import DATA, FPS, MANIFEST, RAW, SOURCES_JSONL, SPLITS, read_jsonl, write_jsonl
from data.extend_sources import tag_genres_cpu
from data.make_manifest import CONTROL, KIND_FRAC, Builder

V3_PREFIX = ("ai_mb_", "real_ovhd_", "real_gbr_", "real_phone_", "ai_Wan21_")
SPLIT_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}


def is_v3(sid: str) -> bool:
    return sid.startswith(V3_PREFIX)


def test_raw_names(n_ai: int = 10) -> set[str]:
    """시험 영상: 원칙 3차 측정 선택 중 실제는 전부, AI는 생성기마다 앞 n_ai개(학습 원본을 남기기 위해)."""
    from ml.principles2 import groups_modern
    return {p.name for _, lab, ps in groups_modern() for p in (ps if lab == 0 else ps[:n_ai])}


def add_sources() -> list[dict]:
    sources = read_jsonl(SOURCES_JSONL)
    by_id = {s["source_id"]: s for s in sources}
    meta = [m for m in read_jsonl(RAW / "normalized_meta.jsonl") if is_v3(m["source_id"]) and (DATA / m["path"]).exists()]
    test = test_raw_names()
    genres = tag_genres_cpu([m for m in meta if m["source_id"] not in by_id])
    rng = random.Random(20261203)
    rest = sorted((m for m in meta if m.get("raw_name") not in test and not m["source_id"].startswith("real_phone_")),
                  key=lambda m: m["source_id"])
    rng.shuffle(rest)
    val = {m["source_id"] for m in rest[:round(len(rest) * 0.15)]}
    for m in meta:
        sid = m["source_id"]
        if sid.startswith("real_phone_"):
            split = "train"
        elif m.get("raw_name") in test:
            split = "test"
        else:
            split = "val" if sid in val else "train"
        if sid in by_id:  # 2차에서 넣은 Wan 2.1·휴대폰은 기존 split 유지(B4 manifest와 어긋나지 않게). 비교 때 제외한다.
            continue
        row = {"source_id": sid, "label": m["label"], "path": m["path"], "duration_s": m["duration_s"],
                                 "origin": m["origin"], "origin_url": None, "license": m["license"],
                                 "generator_id": m["generator_id"], "genre": genres.get(sid, "other"),
                                 "native_fps": m["native_fps"], "native_size": m["native_size"]}
        row["split"] = split
        by_id[sid] = row
    write_jsonl(SOURCES_JSONL, sorted(by_id.values(), key=lambda r: r["source_id"]))
    v3 = [s for s in by_id.values() if is_v3(s["source_id"])]
    c = collections.Counter((s["label"], s["split"]) for s in v3)
    print(f"[v3] 원본 {len(v3)}개 (실제/AI, split):", dict(sorted(c.items())))
    return v3


def build_manifest(pool_all: list[dict], n_total: int, seed: int):
    old = [r for r in read_jsonl(MANIFEST) if not r["video_id"].startswith("v3_")]
    rows = []
    for split, frac in SPLIT_FRAC.items():
        pool = [s for s in pool_all if s["split"] == split]
        rng = random.Random(f"{seed}-{split}-v3")
        b = Builder(pool, rng)
        n = round(n_total * frac)
        kinds = []
        for k, f in KIND_FRAC:
            kinds += [k] * round(n * f)
        kinds = (kinds + ["mix"] * n)[:n]
        rng.shuffle(kinds)
        for i, kind in enumerate(kinds):
            for _ in range(30):
                entry_seed = rng.randrange(1 << 30)
                b.rng = random.Random(entry_seed)
                pieces = b.build(kind, b.rng.uniform(10, 60))
                if pieces and pieces[-1]["end_s"] >= 2:
                    break
            else:
                continue
            ids = {p["id"] for p in pieces}
            gens = sorted({s["generator_id"] for s in pool if s["label"] == 1 and s["source_id"] in ids})
            rows.append({"video_id": f"v3_{split}_{kind}_{i:05d}", "split": split, "duration_s": pieces[-1]["end_s"],
                         "fps": FPS, "control": CONTROL[kind], "sources": pieces, "generator_ids": gens,
                         "seed": entry_seed})
    all_rows = old + rows
    write_jsonl(MANIFEST, all_rows)
    for split in SPLIT_FRAC:
        (SPLITS / f"{split}.txt").write_text("\n".join(r["video_id"] for r in all_rows if r["split"] == split) + "\n",
                                            encoding="utf-8")
    c = collections.Counter((r["split"], r["control"]) for r in rows)
    print(f"[v3] 혼합 {len(rows)}개 추가 (기존 {len(old)}개 유지)")
    for k, v in sorted(c.items(), key=str):
        print(f"  {k}: {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    build_manifest(add_sources(), args.n, args.seed)


if __name__ == "__main__":
    main()
