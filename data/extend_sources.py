"""2차 데이터: 기존 원본·split은 그대로 두고 새 원본(DAVIS·휴대폰 실제, Wan 2.1 AI)을 sources.jsonl에 추가한다.

- 기존 테스트셋을 그대로 남겨 1차 모델과 비교할 수 있게 한다.
- 새 실제 원본: DAVIS는 70/15/15, 휴대폰 촬영은 전부 train(사용자가 별도 영상으로 직접 시험).
- 새 AI 원본(Wan 2.1): 70/15/15.
- 장르는 1차와 같은 CLIP zero-shot(CPU로 돌려 GPU 생성 작업과 겹치지 않게 함).

    uv run python -m data.extend_sources
"""
from __future__ import annotations

import collections
import json
import random

from data.build_sources import GENRE_CACHE, GENRES, load_exclude, middle_frame
from data.common import DATA, RAW, SOURCES_JSONL, read_jsonl, write_jsonl


def tag_genres_cpu(rows):
    cache = json.loads(GENRE_CACHE.read_text(encoding="utf-8")) if GENRE_CACHE.exists() else {}
    todo = [r for r in rows if r["source_id"] not in cache]
    if todo:
        import numpy as np
        import torch
        from transformers import CLIPModel, CLIPProcessor
        name = "openai/clip-vit-base-patch16"
        model = CLIPModel.from_pretrained(name).eval()
        proc = CLIPProcessor.from_pretrained(name)
        labels = list(GENRES)
        emb = lambda o: o if hasattr(o, "norm") else o.pooler_output  # noqa: E731
        with torch.no_grad():
            tf = emb(model.get_text_features(**proc(text=list(GENRES.values()), return_tensors="pt", padding=True)))
            tf = tf / tf.norm(dim=-1, keepdim=True)
            for i in range(0, len(todo), 16):
                batch = todo[i:i + 16]
                imf = emb(model.get_image_features(**proc(images=[middle_frame(DATA / r["path"]) for r in batch],
                                                          return_tensors="pt")))
                imf = imf / imf.norm(dim=-1, keepdim=True)
                for r, p in zip(batch, (100 * imf @ tf.T).softmax(-1).numpy()):
                    cache[r["source_id"]] = labels[int(np.argmax(p))] if p.max() >= 0.4 else "other"
        GENRE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def main():
    old = read_jsonl(SOURCES_JSONL)
    have = {s["source_id"] for s in old}
    excl = load_exclude()
    meta = [m for m in read_jsonl(RAW / "normalized_meta.jsonl")
            if m["source_id"] not in have and m["source_id"] not in excl and (DATA / m["path"]).exists()
            and m["origin"].startswith(("DAVIS", "직접"))]
    genres = tag_genres_cpu(meta)
    rng = random.Random(20261203)
    groups = collections.defaultdict(list)
    for m in meta:
        kind = "phone" if m["source_id"].startswith("real_phone_") else "davis" if m["source_id"].startswith("real_davis_") else "wan"
        groups[kind].append(m)
    new = []
    for kind, ms in groups.items():
        ms = sorted(ms, key=lambda m: m["source_id"])
        rng.shuffle(ms)
        n = len(ms)
        for i, m in enumerate(ms):
            if kind == "phone":
                split = "train"
            else:
                split = "val" if i < round(n * 0.15) else "test" if i < round(n * 0.30) else "train"
            new.append({"source_id": m["source_id"], "label": m["label"], "split": split, "path": m["path"],
                        "duration_s": m["duration_s"], "origin": m["origin"], "origin_url": None, "license": m["license"],
                        "generator_id": m["generator_id"], "genre": genres[m["source_id"]],
                        "native_fps": m["native_fps"], "native_size": m["native_size"]})
    write_jsonl(SOURCES_JSONL, sorted(old + new, key=lambda r: r["source_id"]))
    c = collections.Counter((r["origin"].split(" ")[0], r["split"]) for r in new)
    print(f"추가 {len(new)}개 (기존 {len(old)}개 유지):", dict(c))


if __name__ == "__main__":
    main()
