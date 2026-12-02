"""학습 3종(B0, B1, B3′ × seed 3개)과 실험을 차례로 실행한다. 한 단계가 실패하면 멈춘다.

    powershell -File scripts/start_bg.ps1 train_all -m ml.train_all
    uv run python -m ml.train_all --from B3p     # 특정 단계부터 다시

각 단계는 GPU 락을 기다리므로 특징 캐시가 도는 중에 띄워도 된다(B3′는 캐시가 끝난 뒤에 데이터를 읽는다).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

STEPS = [
    ("B0", ["-m", "ml.train", "--model", "B0", "--seeds", "0", "1", "2"]),
    ("B1", ["-m", "ml.train", "--model", "B1", "--seeds", "0", "1", "2"]),
    ("B3p", ["-m", "ml.train", "--model", "B3p", "--seeds", "0", "1", "2"]),
    ("B1r", ["-m", "ml.train", "--model", "B1r", "--seeds", "0", "1", "2"]),
    ("B3r", ["-m", "ml.train", "--model", "B3r", "--seeds", "0", "1", "2"]),
    ("experiments", ["-m", "ml.run_experiments"]),
    # E2 · LoRA (오래 걸림: --from B2 로 따로 실행)
    ("B2", ["-m", "ml.lora", "--model", "B2", "--seed", "0"]),
    ("B3", ["-m", "ml.lora", "--model", "B3", "--seed", "0"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="B0", choices=[s for s, _ in STEPS])
    args = ap.parse_args()
    names = [s for s, _ in STEPS]
    for name, cmd in STEPS[names.index(args.start):]:
        if name in ("B3p", "B3r"):
            _wait_for_cache()
        t0 = time.time()
        print(f"[train_all] ▶ {name} 시작 {time.strftime('%H:%M:%S')}", flush=True)
        r = subprocess.run([sys.executable, *cmd])
        print(f"[train_all] {'✓' if r.returncode == 0 else '✗'} {name} ({(time.time() - t0) / 60:.1f}분, 종료코드 {r.returncode})",
              flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
    print("[train_all] 전부 끝", flush=True)


def _wait_for_cache():
    """B3′는 CRF 4종 캐시가 모두 필요하다. 다 찰 때까지 기다린다."""
    from data.common import MANIFEST, read_jsonl
    from ml.cache_features import CRFS, cache_path
    rows = [r for r in read_jsonl(MANIFEST) if r["split"] in ("train", "val")]
    while True:
        missing = sum(not cache_path(r["video_id"], c).exists() for r in rows for c in CRFS)
        if missing == 0:
            return
        print(f"[train_all] B3′ 대기: train/val 캐시 {missing}개 남음", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
