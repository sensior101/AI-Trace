"""원격 ZIP에서 필요한 파일만 HTTP Range 요청으로 꺼낸다.

GenVideo-Val.zip(13.9GB)을 통째로 받지 않고, 목차만 읽은 뒤 고른 영상만 받는다.

    uv run python -m data.remote_zip index                 # 목차 → AITRACE_DATA/raw/genvideo_val_index.jsonl
    uv run python -m data.remote_zip select --per-gen 32   # 생성기별 무작위 선택 → raw/ai_select.txt
    uv run python -m data.remote_zip fetch <목록.txt>       # 목록의 멤버만 raw/genvideo_val/ 아래로 추출 (이어받기)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(os.environ.get("AITRACE_DATA", Path(__file__).resolve().parents[2] / "ai-trace-data"))
RAW = DATA / "raw"
SOURCE_URL = "https://modelscope.cn/api/v1/datasets/cccnju/Gen-Video/repo?Revision=master&FilePath=GenVideo-Val.zip"
INDEX = RAW / "genvideo_val_index.jsonl"
OUT = RAW / "genvideo_val"
BLOCK = 1 << 20  # 1 MiB


class HttpRangeFile(io.RawIOBase):
    """seek/read를 HTTP Range 요청으로 바꿔 주는 읽기 전용 파일. zipfile.ZipFile에 그대로 넘길 수 있다."""

    def __init__(self, url: str):
        self.src = url
        self._resolve()
        self.pos = 0
        self._cache: dict[int, bytes] = {}

    def _resolve(self):
        # ModelScope는 서명된 CDN 주소로 302 리다이렉트한다. 서명이 만료되면 다시 받는다.
        req = urllib.request.Request(self.src, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} != {end - start + 1}")
                return data
            except (urllib.error.HTTPError, urllib.error.URLError, IOError, TimeoutError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                    self._resolve()
                wait = 2 ** attempt
                print(f"[remote_zip] 재시도 {attempt + 1}/6 ({e}); {wait}s 대기", file=sys.stderr, flush=True)
                time.sleep(wait)
        raise IOError(f"range {start}-{end} 실패")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        start, end = self.pos, self.pos + n - 1
        if n > 4 * BLOCK:  # 큰 읽기(영상 본문)는 캐시 없이 한 번에
            data = self._get(start, end)
        else:
            parts = []
            for b in range(start // BLOCK, end // BLOCK + 1):
                if b not in self._cache:
                    if len(self._cache) > 64:
                        self._cache.clear()
                    self._cache[b] = self._get(b * BLOCK, min(self.size, (b + 1) * BLOCK) - 1)
                parts.append(self._cache[b])
            blob = b"".join(parts)
            off = start - (start // BLOCK) * BLOCK
            data = blob[off:off + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_zip() -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(SOURCE_URL), buffer_size=BLOCK))


def cmd_index(_args):
    RAW.mkdir(parents=True, exist_ok=True)
    zf = open_zip()
    n = 0
    with open(INDEX, "w", encoding="utf-8") as f:
        for info in zf.infolist():
            if info.is_dir():
                continue
            f.write(json.dumps({"name": info.filename, "size": info.file_size,
                                "compress_size": info.compress_size}, ensure_ascii=False) + "\n")
            n += 1
    print(f"목차 {n}개 → {INDEX}")


def cmd_select(args):
    import collections
    import random
    rows = [json.loads(l) for l in INDEX.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        n = r["name"]
        if n.startswith("__MACOSX") or "/Fake/" not in n or not n.lower().endswith((".mp4", ".mov")):
            continue
        by[n.split("/")[2]].append(n)
    rng = random.Random(args.seed)
    sel = []
    for gen in sorted(by):
        sel += rng.sample(sorted(by[gen]), min(len(by[gen]), args.per_gen))
    out = RAW / "ai_select.txt"
    out.write_text("\n".join(sel) + "\n", encoding="utf-8")
    print(f"{len(sel)}개 → {out}", {g: min(len(v), args.per_gen) for g, v in sorted(by.items())})


def cmd_fetch(args):
    names = [l.strip() for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    zf = open_zip()
    known = {i.filename: i for i in zf.infolist()}
    done = skipped = 0
    t0 = time.time()
    for i, name in enumerate(names, 1):
        dest = OUT / name
        info = known.get(name)
        if info is None:
            print(f"[fetch] 목차에 없음: {name}", file=sys.stderr)
            continue
        if dest.exists() and dest.stat().st_size == info.file_size:
            skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with zf.open(info) as src, open(tmp, "wb") as out:
            while chunk := src.read(4 * BLOCK):
                out.write(chunk)
        tmp.replace(dest)
        done += 1
        if i % 10 == 0 or i == len(names):
            print(f"[fetch] {i}/{len(names)} 새로 {done}, 건너뜀 {skipped}, {time.time() - t0:.0f}s", flush=True)
    print(f"[fetch] 완료: 새로 {done}, 건너뜀 {skipped}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    sub.add_parser("index").set_defaults(fn=cmd_index)
    p = sub.add_parser("select")
    p.add_argument("--per-gen", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261202)
    p.set_defaults(fn=cmd_select)
    p = sub.add_parser("fetch")
    p.add_argument("list")
    p.set_defaults(fn=cmd_fetch)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
