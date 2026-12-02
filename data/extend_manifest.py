"""2차 혼합 레시피: 기존 manifest는 그대로 두고, 새 원본(DAVIS·휴대폰·Wan 2.1)이 많이 들어간 혼합 영상을 추가한다.

- 기존과 같은 구성(일반·C1~C4)과 같은 규칙(편집 리듬 맞춤, 같은 split 원본만)으로 만든다.
- 새 원본이 더 자주 뽑히도록 후보 목록에서 새 원본을 3배로 늘린다.
- video_id는 "v2_"로 시작해 기존 것과 구분한다.

    uv run python -m data.extend_manifest --n 800
"""
from __future__ import annotations

import argparse
import collections

from data.common import FPS, MANIFEST, SOURCES_JSONL, SPLITS, read_jsonl, write_jsonl
from data.make_manifest import CONTROL, KIND_FRAC, Builder

import random

NEW_PREFIX = ("real_davis_", "real_phone_", "ai_Wan21_")
SPLIT_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}


def is_new(sid: str) -> bool:
    return sid.startswith(NEW_PREFIX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    sources = read_jsonl(SOURCES_JSONL)
    old_rows = [r for r in read_jsonl(MANIFEST) if not r["video_id"].startswith("v2_")]
    rows = []
    for split, frac in SPLIT_FRAC.items():
        pool = [s for s in sources if s["split"] == split]
        weighted = pool + [s for s in pool if is_new(s["source_id"])] * 2  # 새 원본 3배
        rng = random.Random(f"{args.seed}-{split}-v2")
        b = Builder(weighted, rng)
        b.ai_durs = sorted(min(10.0, s["duration_s"]) for s in pool if s["label"] == 1 and s["duration_s"] >= 1.0)
        n = round(args.n * frac)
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
                if pieces and any(is_new(p["id"]) for p in pieces) and pieces[-1]["end_s"] >= 2:
                    break
            else:
                continue
            gens = sorted({s["generator_id"] for s in pool if s["label"] == 1 and s["source_id"] in {p["id"] for p in pieces}})
            rows.append({"video_id": f"v2_{split}_{kind}_{i:05d}", "split": split, "duration_s": pieces[-1]["end_s"],
                         "fps": FPS, "control": CONTROL[kind], "sources": pieces, "generator_ids": gens,
                         "seed": entry_seed})
    write_jsonl(MANIFEST, old_rows + rows)
    all_rows = old_rows + rows
    for split in SPLIT_FRAC:
        (SPLITS / f"{split}.txt").write_text("\n".join(r["video_id"] for r in all_rows if r["split"] == split) + "\n",
                                            encoding="utf-8")
    c = collections.Counter((r["split"], r["control"]) for r in rows)
    newshare = sum(p["end_s"] - p["start_s"] for r in rows for p in r["sources"] if is_new(p["id"])) / sum(r["duration_s"] for r in rows)
    print(f"v2 혼합 {len(rows)}개 추가 (기존 {len(old_rows)}개 유지), 새 원본 시간 비율 {newshare:.2f}")
    for k, v in sorted(c.items(), key=str):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
