"""GPU 1장을 여러 프로세스가 나눠 쓰기 위한 파일 락.

    from tools.gpu_lock import gpu_lock
    with gpu_lock("B:extract_features"):
        ...  # GPU 작업

다른 프로세스가 쥐고 있으면 풀릴 때까지 기다린다. 누가 쥐고 있는지는 lock 파일 옆 .owner에 기록된다.
"""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

LOCK_DIR = Path(os.environ.get("AITRACE_DATA", r"C:\서현\프로젝트\ai-trace-data"))
LOCK_PATH = LOCK_DIR / "gpu.lock"


@contextlib.contextmanager
def gpu_lock(owner: str, poll_s: float = 2.0, log_every_s: float = 60.0):
    import msvcrt  # Windows 전용

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_PATH, "a+b")
    waited, last_log = 0.0, 0.0
    while True:
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if waited - last_log >= log_every_s:
                holder = (LOCK_PATH.with_suffix(".owner")).read_text(encoding="utf-8", errors="ignore") \
                    if LOCK_PATH.with_suffix(".owner").exists() else "?"
                print(f"[gpu_lock] {owner}: 대기 중 ({waited:.0f}s), 사용 중: {holder}", flush=True)
                last_log = waited
            time.sleep(poll_s)
            waited += poll_s
    LOCK_PATH.with_suffix(".owner").write_text(f"{owner} pid={os.getpid()} since={time.strftime('%H:%M:%S')}",
                                               encoding="utf-8")
    try:
        yield
    finally:
        try:
            LOCK_PATH.with_suffix(".owner").write_text("", encoding="utf-8")
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            fh.close()


@contextlib.contextmanager
def try_gpu_lock(owner: str):
    """GPU 락을 기다리지 않고 한 번만 시도한다. 잡으면 True, 다른 작업이 쓰는 중이면 False를 넘긴다.
    웹 추론처럼 기다리면 안 되는 작업은 False일 때 CPU로 돈다."""
    import msvcrt

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_PATH, "a+b")
    try:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        got = True
    except OSError:
        got = False
    try:
        if got:
            LOCK_PATH.with_suffix(".owner").write_text(f"{owner} pid={os.getpid()} since={time.strftime('%H:%M:%S')}",
                                                       encoding="utf-8")
        yield got
    finally:
        try:
            if got:
                LOCK_PATH.with_suffix(".owner").write_text("", encoding="utf-8")
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            fh.close()
