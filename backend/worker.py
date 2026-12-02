"""프로세스 안 단일 워커. GPU가 하나라 작업을 한 번에 하나씩 순서대로 처리한다."""
from __future__ import annotations

import json
import queue
import threading
import traceback

from backend import db
from backend.config import JOBS_DIR, PREDICTOR

_q: "queue.Queue[str]" = queue.Queue()
_started = threading.Event()


def _predictor():
    if PREDICTOR == "real":
        from ml.infer import predict
    else:
        from backend.stub_predictor import predict
    return predict


def submit(job_id: str):
    _q.put(job_id)


def queue_size() -> int:
    return _q.qsize()


def _run(job_id: str):
    job = db.get(job_id)
    if job is None:
        return
    jd = JOBS_DIR / job_id
    stages = {"decoding": (0, 30), "inference": (30, 70), "explaining": (70, 90), "saving": (90, 99)}

    def progress(stage: str, pct: int):
        db.update(job_id, stage=stage, progress=max(0, min(99, int(pct))))

    db.update(job_id, status="running", stage="decoding", progress=1)
    try:
        result = _predictor()(jd / f"input.{job['ext']}", jd / "result", progress)
        result["job_id"] = job_id
        result["video_url"] = f"/api/v1/jobs/{job_id}/video"
        from tests.test_contracts import validate_analysis_result
        validate_analysis_result(result)  # 계약 위반은 사용자에게 잘못된 결과를 보여 주느니 실패로 처리
        (jd / "result").mkdir(parents=True, exist_ok=True)
        (jd / "result" / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        db.update(job_id, status=result["status"], stage="done", progress=100, error=None)
    except ValueError as e:
        msg = str(e)
        if msg.startswith("UNDECODABLE"):
            err = {"code": "UNDECODABLE", "message": "영상을 디코딩할 수 없습니다. 다른 파일로 다시 업로드해 주세요.",
                   "retryable": False}
        else:
            err = {"code": "INTERNAL", "message": "분석 중 오류가 발생했습니다. 다시 업로드해 주세요.", "retryable": True}
        traceback.print_exc()
        db.update(job_id, status="failed", error=err)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        db.update(job_id, status="failed",
                  error={"code": "INTERNAL", "message": "분석 중 오류가 발생했습니다. 다시 업로드해 주세요.", "retryable": True})


def _loop():
    while True:
        _run(_q.get())
        _q.task_done()


def start():
    if not _started.is_set():
        _started.set()
        threading.Thread(target=_loop, name="aitrace-worker", daemon=True).start()
