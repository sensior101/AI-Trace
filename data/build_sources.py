"""정규화된 원본으로 sources.jsonl을 만든다: CLIP zero-shot 장르 + 원본 단위 층화 split.

- 장르는 실제·AI 모두 같은 방법(가운데 프레임의 CLIP zero-shot)으로 붙여 장르 표기 자체가 출처를 드러내지 않게 한다.
- split은 (label, 생성기 또는 장르)별로 층화해 70/15/15. 같은 source_id는 한 split에만.
- --holdout-generator 로 지정한 생성기는 전부 test (E4용).
- --per-class 로 클래스당 개수를 맞춘다(생성기별로 고르게).

    uv run python -m data.build_sources --per-class 200
"""
from __future__ import annotations

import argparse
import collections
import json
import random

import numpy as np

from data.common import DATA, RAW, REPO, SOURCES_JSONL, read_jsonl, write_jsonl

GENRES = {
    "landscape": "a video frame of a natural landscape, sky, sea or mountains",
    "people": "a video frame of people or a person",
    "city": "a video frame of a city street, buildings or indoor room",
    "animal": "a video frame of an animal",
    "object": "a close-up video frame of an object, food or product",
}
GENRE_CACHE = RAW / "genre_cache.json"
EXCLUDE = REPO / "data" / "exclude.tsv"


def load_exclude() -> dict[str, str]:
    out = {}
    for line in EXCLUDE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            sid, _, why = line.partition("	")
            out[sid.strip()] = why.strip()
    return out


def _emb(out):
    """transformers 5.x는 get_*_features가 출력 객체를 돌려준다(사영된 임베딩 = pooler_output)."""
    return out if hasattr(out, "norm") else out.pooler_output


def middle_frame(path):
    import av
    with av.open(str(path)) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return frames[len(frames) // 2]


def tag_genres(rows: list[dict]) -> dict[str, str]:
    cache = json.loads(GENRE_CACHE.read_text(encoding="utf-8")) if GENRE_CACHE.exists() else {}
    todo = [r for r in rows if r["source_id"] not in cache]
    if todo:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from tools.gpu_lock import gpu_lock

        name = "openai/clip-vit-base-patch16"
        with gpu_lock("data:build_sources genre"):
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = CLIPModel.from_pretrained(name).to(dev).eval()
            proc = CLIPProcessor.from_pretrained(name)
            labels = list(GENRES)
            with torch.no_grad():
                t = proc(text=list(GENRES.values()), return_tensors="pt", padding=True).to(dev)
                tf = _emb(model.get_text_features(**t))
                tf = tf / tf.norm(dim=-1, keepdim=True)
                for i in range(0, len(todo), 32):
                    batch = todo[i:i + 32]
                    imgs = [middle_frame(DATA / r["path"]) for r in batch]
                    px = proc(images=imgs, return_tensors="pt").to(dev)
                    imf = _emb(model.get_image_features(**px))
                    imf = imf / imf.norm(dim=-1, keepdim=True)
                    probs = (100 * imf @ tf.T).softmax(-1).cpu().numpy()
                    for r, p in zip(batch, probs):
                        cache[r["source_id"]] = labels[int(np.argmax(p))] if p.max() >= 0.4 else "other"
        GENRE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def pick_balanced(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """클래스당 per_class개. AI는 생성기별로 고르게(라운드로빈)."""
    rng = random.Random(seed)
    real = [r for r in rows if r["label"] == 0]
    rng.shuffle(real)
    by_gen = collections.defaultdict(list)
    for r in rows:
        if r["label"] == 1:
            by_gen[r["generator_id"]].append(r)
    for v in by_gen.values():
        rng.shuffle(v)
    ai, gens = [], sorted(by_gen)
    while len(ai) < per_class and any(by_gen[g] for g in gens):
        for g in gens:
            if by_gen[g] and len(ai) < per_class:
                ai.append(by_gen[g].pop())
    return real[:per_class] + ai


def assign_splits(rows: list[dict], seed: int, holdout: str | None) -> None:
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in rows:
        if holdout and r["generator_id"] == holdout:
            r["split"] = "test"
            continue
        key = (r["label"], r["generator_id"] if r["label"] else r["genre"])
        strata[key].append(r)
    for key in sorted(strata, key=str):
        group = sorted(strata[key], key=lambda r: r["source_id"])
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        n_test = max(1, round(n * 0.15)) if n >= 3 else 0
        for i, r in enumerate(group):
            r["split"] = "val" if i < n_val else "test" if i < n_val + n_test else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--holdout-generator", default=None)
    args = ap.parse_args()

    meta = read_jsonl(RAW / "normalized_meta.jsonl")
    excl = load_exclude()
    meta = [m for m in meta if (DATA / m["path"]).exists() and m["source_id"] not in excl]
    print(f"제외 목록 {len(excl)}개 적용 → 후보 {len(meta)}개")
    rows = pick_balanced(meta, args.per_class, args.seed)
    genres = tag_genres(rows)
    out = []
    for m in rows:
        out.append({
            "source_id": m["source_id"], "label": m["label"], "split": None, "path": m["path"],
            "duration_s": m["duration_s"], "origin": m["origin"], "origin_url": None, "license": m["license"],
            "generator_id": m["generator_id"], "genre": genres[m["source_id"]],
            "native_fps": m["native_fps"], "native_size": m["native_size"],
        })
    assign_splits(out, args.seed, args.holdout_generator)
    out.sort(key=lambda r: r["source_id"])
    write_jsonl(SOURCES_JSONL, out)

    c = collections.Counter((r["split"], r["label"]) for r in out)
    print(f"sources.jsonl {len(out)}개 →", SOURCES_JSONL)
    for s in ("train", "val", "test"):
        print(f"  {s:5s} 실제 {c[(s, 0)]:4d}  AI {c[(s, 1)]:4d}")
    print("  장르:", dict(collections.Counter((r['label'], r['genre']) for r in out)))


if __name__ == "__main__":
    main()
