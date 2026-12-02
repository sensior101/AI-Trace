"""manifest의 모든 혼합 영상을 CRF별로 렌더 → 4fps 샘플 → CLIP 특징 → npz 캐시. 렌더 파일은 바로 지운다.

- CRF 18 = 원본 규격(정규화 원본도 CRF 18) / 23 / 28 / 35 = 압축 실험·증강용.
- 렌더와 디코딩은 CPU 프로세스 여러 개, CLIP은 GPU 하나(gpu_lock).
- 이미 있는 캐시는 건너뛰므로 중단 후 다시 실행하면 이어서 한다.

    uv run python -m ml.cache_features --workers 12            # 전부
    uv run python -m ml.cache_features --split test --crf 18  # 일부만

캐시: AITRACE_DATA/features/clipb16_cls768/{video_id}_crf{crf}.npz  (times f32, feats f16 [T,768], valid bool)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from data.common import DATA, MANIFEST, read_jsonl
from ml.features import FEAT_ID

CRFS = (18, 23, 28, 35)
FEAT_DIR = DATA / "features" / FEAT_ID


def cache_path(video_id: str, crf: int, feat_dir: Path | None = None) -> Path:
    return (feat_dir or FEAT_DIR) / f"{video_id}_crf{crf}.npz"


def _work(job):
    """CPU 작업자: 렌더 → 샘플링 → CLIP 입력 텐서(uint8로 반환해 전송량을 줄인다)."""
    entry, crf = job
    from data.render import render_mix
    from ml.preprocess import sample_frames

    tmp = Path(tempfile.gettempdir()) / f"aitrace_{os.getpid()}_{entry['video_id']}_{crf}.mp4"
    try:
        render_mix(entry, crf, tmp)
        times, frames, valid = sample_frames(tmp)
        return entry["video_id"], crf, times, frames, valid, None
    except Exception as e:  # noqa: BLE001
        return entry["video_id"], crf, None, None, None, repr(e)[-300:]
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--split", default=None)
    ap.add_argument("--crf", type=int, nargs="*", default=list(CRFS))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    rows = [r for r in read_jsonl(MANIFEST) if args.split in (None, r["split"])]
    # test → val → train 순서: 평가에 필요한 것부터 채운다
    order = {"test": 0, "val": 1, "train": 2}
    jobs = [(r, c) for c in args.crf for r in sorted(rows, key=lambda r: order[r["split"]])
            if not cache_path(r["video_id"], c).exists()]
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    total = len(jobs)
    print(f"[cache] 할 일 {total}개 (이미 있음 {len(rows) * len(args.crf) - total}), 작업자 {args.workers}", flush=True)
    if not total:
        return

    from tools.gpu_lock import gpu_lock
    from ml.features import FrameEncoder
    from ml.preprocess import to_clip_tensor

    t0, done, failed = time.time(), 0, 0
    with gpu_lock("ml:cache_features"):
        enc = FrameEncoder()
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for vid, crf, times, frames, valid, err in pool.imap_unordered(_work, jobs, chunksize=1):
                if err:
                    failed += 1
                    print(f"[cache] 실패 {vid} crf{crf}: {err}", flush=True)
                    continue
                feats = enc.encode(to_clip_tensor(frames), batch_size=args.batch)
                p = cache_path(vid, crf)
                tmp = p.with_suffix(".tmp.npz")
                np.savez(tmp, times=times, feats=feats, valid=valid)
                tmp.replace(p)
                done += 1
                if done % 20 == 0 or done == total:
                    el = time.time() - t0
                    eta = el / done * (total - done)
                    print(f"[cache] {done}/{total} ({done / el * 60:.1f}개/분) 남은 시간 약 {eta / 60:.0f}분, 실패 {failed}",
                          flush=True)
    print(f"[cache] 끝: 완료 {done}, 실패 {failed}, {(time.time() - t0) / 60:.1f}분", flush=True)


if __name__ == "__main__":
    main()
