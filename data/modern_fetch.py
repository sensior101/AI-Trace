"""최신 생성기 데이터(AIGVDBench, GenBuster-200K-mini)에서 필요한 영상만 HTTP Range로 꺼낸다.

옛 생성기(GenVideo, 2023~24 초)는 "변화가 적으면 AI" 같은 구세대 지름길을 만든다(reports/PRINCIPLES.md 2차).
그래서 2024~25년 상용·오픈 생성기와 고화질 실제 영상(OpenVid-HD)으로 바꾼다.

    uv run python -m data.modern_fetch plan            # 목차만 읽고 개수·예상 용량 출력
    uv run python -m data.modern_fetch fetch           # 선택 영상 추출 → raw/modern_bench/, 목록 modern_bench.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

from data.remote_zip import BLOCK, RAW, HttpRangeFile

HF = "https://huggingface.co/datasets/{rid}/resolve/main/{path}"
OUT = RAW / "modern_bench"
LIST = RAW / "modern_bench.jsonl"
MAX_BYTES = 40 << 20  # 40MB 넘는 영상은 건너뜀

AIGV = "AIGVDBench/AIGVDBench"
GB = "l8cv/GenBuster-200K-mini"
# (데이터셋, zip 경로, 생성기 이름, 라벨, 개수, 하위 폴더 필터)
TARGETS = [
    (AIGV, "AIGVDBench/ClosedSource/kling.zip", "kling", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/Gen3.zip", "gen3", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/Luma.zip", "luma", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/Sora.zip", "sora", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/Jimeng.zip", "jimeng", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/vidu.zip", "vidu", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/wan.zip", "wan_api", 1, 40, None),
    (AIGV, "AIGVDBench/ClosedSource/pika.zip", "pika", 1, 25, None),
    (AIGV, "AIGVDBench/OpenSource/T2V/HunyuanVideo.zip", "hunyuan", 1, 30, None),
    (AIGV, "AIGVDBench/OpenSource/T2V/LTX.zip", "ltx", 1, 25, None),
    (AIGV, "AIGVDBench/OpenSource/I2V/LTX.zip", "ltx_i2v", 1, 20, None),
    (AIGV, "AIGVDBench/OpenSource/T2V/Cogvideox1.5.zip", "cogvideox15", 1, 30, None),
    (AIGV, "AIGVDBench/OpenSource/T2V/EasyAnimate.zip", "easyanimate", 1, 25, None),
    (AIGV, "AIGVDBench/OpenSource/I2V/EasyAnimate.zip", "easyanimate_i2v", 1, 20, None),
    (AIGV, "AIGVDBench/OpenSource/T2V/Pyramid-Flow.zip", "pyramidflow", 1, 25, None),
    (AIGV, "AIGVDBench/OpenSource/T2V/Wan2.1.zip", "wan21_bench", 1, 30, None),
    (AIGV, "AIGVDBench/Real/Real.zip", "openvid_hd", 0, 450, None),
    (GB, "GenBuster-200K-mini.zip", "genbuster_real", 0, 250, "train/real/"),
]
LICENSE = {AIGV: "CC-BY-4.0 (AIGVDBench)", GB: "MIT (GenBuster-200K)"}


def open_zip(rid: str, path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(HF.format(rid=rid, path=path)), buffer_size=BLOCK))


def choose(zf: zipfile.ZipFile, n: int, sub: str | None, seed: int):
    cand = [i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith((".mp4", ".mov", ".webm"))
            and not i.filename.startswith("__MACOSX") and 50_000 < i.file_size < MAX_BYTES
            and (sub is None or i.filename.startswith(sub))]
    cand.sort(key=lambda i: i.filename)
    return random.Random(seed).sample(cand, min(n, len(cand))), len(cand)


def cmd(args):
    done_names = set()
    if LIST.exists():
        done_names = {json.loads(l)["member"] for l in LIST.read_text(encoding="utf-8").splitlines() if l.strip()}
    total_bytes = 0
    for k, (rid, path, gen, label, n, sub) in enumerate(TARGETS):
        try:
            zf = open_zip(rid, path)
        except Exception as e:  # noqa: BLE001
            print(f"[modern] {gen} 열기 실패: {e}", file=sys.stderr)
            continue
        sel, avail = choose(zf, n, sub, 20261203 + k)
        b = sum(i.file_size for i in sel)
        total_bytes += b
        print(f"[modern] {gen}: 후보 {avail}, 선택 {len(sel)}, {b / 1e6:.0f}MB", flush=True)
        if args.cmd == "plan":
            continue
        t0 = time.time()
        with LIST.open("a", encoding="utf-8") as lf:
            for i in sel:
                if i.filename in done_names:
                    continue
                dest = OUT / gen / Path(i.filename).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                with zf.open(i) as src, open(tmp, "wb") as out:
                    while chunk := src.read(4 * BLOCK):
                        out.write(chunk)
                tmp.replace(dest)
                lf.write(json.dumps({"member": i.filename, "path": str(dest.relative_to(RAW)).replace("\\", "/"),
                                     "generator": gen, "label": label, "dataset": rid, "zip": path,
                                     "license": LICENSE[rid]}, ensure_ascii=False) + "\n")
        print(f"[modern] {gen} 완료 {time.time() - t0:.0f}s", flush=True)
    print(f"[modern] 합계 {total_bytes / 1e9:.2f}GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "fetch"])
    cmd(ap.parse_args())
