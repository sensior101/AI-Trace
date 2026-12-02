"""Kinetics-400 val tar.gz에서 mp4를 N개만 꺼낸다. 다 꺼내면 tar를 지운다.

    uv run python -m data.extract_kinetics --n 260
"""
from __future__ import annotations

import argparse
import tarfile

from data.common import RAW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=str(RAW / "kinetics" / "k400_val_part_0.tar.gz"))
    ap.add_argument("--n", type=int, default=260, help="여유분 포함 개수 (정규화 실패 대비)")
    ap.add_argument("--keep-tar", action="store_true")
    args = ap.parse_args()

    out = RAW / "kinetics" / "clips"
    out.mkdir(parents=True, exist_ok=True)
    have = len(list(out.glob("*.mp4")))
    if have >= args.n:
        print(f"이미 {have}개 있음")
        return
    got = have
    with tarfile.open(args.tar, "r|gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.lower().endswith(".mp4")):
                continue
            dest = out / m.name.split("/")[-1]
            if dest.exists():
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            dest.write_bytes(src.read())
            got += 1
            if got >= args.n:
                break
    print(f"Kinetics 클립 {got}개 → {out}")
    if not args.keep_tar and got >= args.n:
        RAW.joinpath("kinetics", "k400_val_part_0.tar.gz").unlink(missing_ok=True)
        print("tar 삭제")


if __name__ == "__main__":
    main()
