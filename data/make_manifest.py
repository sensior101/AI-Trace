"""혼합 영상 레시피(manifest.jsonl)와 splits/*.txt를 만든다. 영상은 만들지 않는다(render.py가 필요할 때 만든다).

구성(기본 1,000개, split 비율은 원본 split과 같게 70/15/15):
  일반 혼합 60% (이 중 일부는 한 장르로만 만든 C4_genre_matched). 실제 구간·AI 구간 모두 1~3조각.
  C3 무편집 10% (실제 5%, AI 5%)
  C1 실제+실제 10%, C2 AI+AI 10%  — 장면 전환만으로 점수가 오르는지 보는 대조군

조각 길이: AI는 클립 길이 그대로(최대 10초, 대부분 1~4초). **실제 조각 길이는 AI 클립 길이 분포에서 뽑는다** —
그래야 "컷이 잦으면 AI" 같은 편집 리듬이 단서가 되지 않는다. AI 구간은 AI 클립 1~3개를 이어 만든다.
모든 경계는 1/8초(프레임) 단위.

    uv run python -m data.make_manifest --n 1000
"""
from __future__ import annotations

import argparse
import collections
import math
import random

from data.common import FPS, MANIFEST, SOURCES_JSONL, SPLITS, read_jsonl, write_jsonl

SPLIT_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
KIND_FRAC = [("mix", 0.45), ("c4", 0.15), ("c3r", 0.05), ("c3a", 0.05), ("c1", 0.10), ("c2", 0.10)]
CONTROL = {"mix": None, "c4": "C4_genre_matched", "c3r": "C3_unedited", "c3a": "C3_unedited",
           "c1": "C1_real_real", "c2": "C2_ai_ai"}


def q(x: float) -> float:
    """프레임 단위로 내림."""
    return math.floor(x * FPS + 1e-6) / FPS


class Builder:
    def __init__(self, sources: list[dict], rng: random.Random):
        self.rng = rng
        self.real = [s for s in sources if s["label"] == 0]
        self.ai = [s for s in sources if s["label"] == 1]
        self.ai_durs = sorted(min(10.0, q(s["duration_s"])) for s in self.ai if q(s["duration_s"]) >= 1.0)

    def piece(self, src: dict, t0: float, want: float) -> dict | None:
        avail = q(src["duration_s"])
        length = q(min(want, avail))
        if length < 1.0:
            return None
        src_start = q(self.rng.uniform(0, avail - length)) if avail - length > 0 else 0.0
        return {"id": src["source_id"], "src_start_s": src_start, "start_s": t0, "end_s": round(t0 + length, 4),
                "label": src["label"]}

    def real_piece(self, pool, t0):
        for _ in range(20):
            p = self.piece(self.rng.choice(pool), t0, self.rng.choice(self.ai_durs))
            if p:
                return p
        return None

    def ai_run(self, pool, t0, k):
        out, t = [], t0
        gens = set()
        for _ in range(k * 10):
            if len(out) == k:
                break
            s = self.rng.choice(pool)
            if s["generator_id"] in gens and len(gens) < len({x["generator_id"] for x in pool}):
                continue
            p = self.piece(s, t, 10.0)
            if p:
                out.append(p)
                gens.add(s["generator_id"])
                t = p["end_s"]
        return out

    def build(self, kind: str, target: float) -> list[dict]:
        rng = self.rng
        real, ai = self.real, self.ai
        if kind == "c4":
            genres = [g for g in {s["genre"] for s in real} & {s["genre"] for s in ai}
                      if sum(s["genre"] == g for s in real) >= 3 and sum(s["genre"] == g for s in ai) >= 3]
            if not genres:
                return []
            g = rng.choice(sorted(genres))
            real = [s for s in real if s["genre"] == g]
            ai = [s for s in ai if s["genre"] == g]
        if kind == "c3r":
            p = self.real_piece(real, 0.0)
            for _ in range(20):
                p = self.piece(rng.choice(real), 0.0, rng.uniform(2, 10))
                if p and p["end_s"] >= 2:
                    return [p]
            return []
        if kind == "c3a":
            for _ in range(50):
                s = rng.choice(ai)
                if q(s["duration_s"]) >= 2:
                    return [self.piece(s, 0.0, 10.0)]
            return []
        pieces, t = [], 0.0
        if kind == "c1":
            while t < target:
                p = self.real_piece(real, t)
                pieces.append(p)
                t = p["end_s"]
            return pieces if len(pieces) >= 2 else []
        if kind == "c2":
            while t < target:
                run = self.ai_run(ai, t, 1)
                pieces += run
                t = run[-1]["end_s"]
            return pieces if len(pieces) >= 2 else []
        # mix / c4: 실제 조각과 AI 구간(1~3클립)을 번갈아. 첫 조각 종류는 무작위.
        use_ai = rng.random() < 0.5
        n_ai_runs = 0
        while t < target or n_ai_runs == 0 or all(p["label"] == 1 for p in pieces):
            if use_ai:
                run = self.ai_run(ai, t, rng.randint(1, 3))
                if not run:
                    return []
                pieces += run
                n_ai_runs += 1
            else:
                for _ in range(rng.randint(1, 3)):  # 실제 구간도 1~3조각 → 구간 안 컷 수가 AI와 같다
                    pieces.append(self.real_piece(real, pieces[-1]["end_s"] if pieces else t))
            t = pieces[-1]["end_s"]
            use_ai = not use_ai
            if t > 120:
                return []
        return pieces


def make_split(split: str, sources: list[dict], n: int, seed: int, start_idx: int) -> list[dict]:
    rng = random.Random(f"{seed}-{split}")
    b = Builder(sources, rng)
    kinds = []
    for k, frac in KIND_FRAC:
        kinds += [k] * round(n * frac)
    kinds = (kinds + ["mix"] * n)[:n]
    rng.shuffle(kinds)
    rows = []
    for i, kind in enumerate(kinds):
        for attempt in range(20):
            entry_seed = rng.randrange(1 << 30)
            b.rng = random.Random(entry_seed)
            pieces = b.build(kind, b.rng.uniform(10, 60))
            if pieces:
                break
        else:
            continue
        dur = pieces[-1]["end_s"]
        if dur < 2:
            continue
        gens = sorted({s["generator_id"] for s in sources if s["label"] == 1
                       and s["source_id"] in {p["id"] for p in pieces}})
        rows.append({"video_id": f"{split}_{kind}_{start_idx + i:05d}", "split": split, "duration_s": dur, "fps": FPS,
                     "control": CONTROL[kind], "sources": pieces, "generator_ids": gens, "seed": entry_seed})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    sources = read_jsonl(SOURCES_JSONL)
    by_split = collections.defaultdict(list)
    for s in sources:
        by_split[s["split"]].append(s)
    rows, idx = [], 0
    for split, frac in SPLIT_FRAC.items():
        n = round(args.n * frac)
        rows += make_split(split, by_split[split], n, args.seed, idx)
        idx += n
    write_jsonl(MANIFEST, rows)
    SPLITS.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_FRAC:
        (SPLITS / f"{split}.txt").write_text("\n".join(r["video_id"] for r in rows if r["split"] == split) + "\n",
                                            encoding="utf-8")
    c = collections.Counter((r["split"], r["control"]) for r in rows)
    print(f"manifest {len(rows)}개 → {MANIFEST}")
    for k, v in sorted(c.items(), key=str):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
