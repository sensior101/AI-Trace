"""AI-TRACE API (/api/v1). 응답 형식은 contracts/*.schema.json.

    uv run uvicorn backend.app:app --port 8000            # 스텁 예측기
    $env:AITRACE_PREDICTOR="real"; uv run uvicorn ...     # 실제 모델
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import db, worker
from backend.config import (ALLOWED_CONTAINERS, ALLOWED_EXT, JOBS_DIR, MAX_BYTES, MAX_DURATION_S, MIN_DURATION_S)

ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
ASSET_RE = re.compile(r"^[a-z0-9_]+$")
SEG_RE = re.compile(r"^s[0-9]+$")
MAX_QUEUE = 20


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        self.status, self.code, self.message, self.retryable = status, code, message, retryable


def _err(status, code, message, retryable=False):
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message, "retryable": retryable}})


@asynccontextmanager
async def lifespan(_app):
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    db.init()
    worker.start()
    yield


app = FastAPI(title="AI-TRACE", lifespan=lifespan)


@app.exception_handler(ApiError)
async def _api_error(_req, e: ApiError):
    return _err(e.status, e.code, e.message, e.retryable)


@app.exception_handler(StarletteHTTPException)
async def _http_error(_req, e: StarletteHTTPException):
    code = {404: "NOT_FOUND", 405: "BAD_REQUEST", 413: "FILE_TOO_LARGE"}.get(e.status_code, "BAD_REQUEST")
    return _err(e.status_code, code, "요청한 항목을 찾을 수 없습니다." if e.status_code == 404 else "잘못된 요청입니다.")


@app.exception_handler(RequestValidationError)
async def _validation_error(_req, _e):
    return _err(400, "BAD_REQUEST", "잘못된 요청입니다. 영상 파일을 file 필드로 보내 주세요.")


@app.exception_handler(Exception)
async def _internal(_req, _e):
    return _err(500, "INTERNAL", "서버 내부 오류가 발생했습니다.", True)


def _job_or_404(job_id: str) -> dict:
    job = db.get(job_id) if ID_RE.match(job_id) else None
    if job is None:
        raise ApiError(404, "NOT_FOUND", "작업을 찾을 수 없습니다.")
    return job


def _result_or_409(job: dict) -> dict:
    if job["status"] not in ("completed", "partial"):
        if job["status"] == "failed":
            raise ApiError(409, "RESULT_NOT_READY", "분석에 실패한 작업입니다.")
        raise ApiError(409, "RESULT_NOT_READY", "분석이 아직 끝나지 않았습니다.", True)
    return json.loads((JOBS_DIR / job["id"] / "result" / "result.json").read_text(encoding="utf-8"))


def _probe(path: Path) -> tuple[str, float]:
    import av
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise ApiError(415, "UNSUPPORTED_VIDEO", "영상 트랙이 없는 파일입니다.")
            fmt = c.format.name
            dur = float(c.duration) / 1e6 if c.duration else 0.0
            if dur <= 0:
                st = c.streams.video[0]
                dur = float(st.duration * st.time_base) if st.duration else 0.0
    except ApiError:
        raise
    except Exception:  # noqa: BLE001
        raise ApiError(415, "UNSUPPORTED_VIDEO", "지원하지 않는 영상 형식이거나 손상된 파일입니다.")
    if not any(f in ALLOWED_CONTAINERS for f in fmt.split(",")):
        raise ApiError(415, "UNSUPPORTED_VIDEO", "MP4, MOV, WEBM 영상만 지원합니다.")
    return fmt, dur


@app.post("/api/v1/jobs", status_code=202)
async def create_job(file: UploadFile):
    ext = ALLOWED_EXT.get(Path(file.filename or "").suffix.lower())
    if ext is None:
        raise ApiError(415, "UNSUPPORTED_VIDEO", "MP4, MOV, WEBM 영상만 지원합니다.")
    if worker.queue_size() >= MAX_QUEUE:
        raise ApiError(429, "BAD_REQUEST", "대기 중인 작업이 많습니다. 잠시 후 다시 시도해 주세요.", True)
    job_id = str(uuid.uuid4())
    jd = JOBS_DIR / job_id
    jd.mkdir(parents=True)
    dest = jd / f"input.{ext}"  # 사용자 파일명은 쓰지 않는다
    size = 0
    try:
        with open(dest, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ApiError(413, "FILE_TOO_LARGE", "파일이 100MB를 넘습니다.")
                out.write(chunk)
        _, dur = _probe(dest)
        if not (MIN_DURATION_S <= dur <= MAX_DURATION_S):
            raise ApiError(422, "INVALID_DURATION", f"영상 길이는 2초~120초여야 합니다(현재 {dur:.1f}초).")
    except ApiError:
        shutil.rmtree(jd, ignore_errors=True)
        raise
    db.create(job_id, ext, dur)
    worker.submit(job_id)
    return {"job_id": job_id, "status": "queued", "status_url": f"/api/v1/jobs/{job_id}"}


@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str):
    j = _job_or_404(job_id)
    return {"job_id": j["id"], "status": j["status"], "stage": j["stage"], "progress": j["progress"],
            "error": j["error"], "result_ready": j["status"] in ("completed", "partial")}


@app.get("/api/v1/jobs/{job_id}/result")
def job_result(job_id: str):
    return _result_or_409(_job_or_404(job_id))


@app.get("/api/v1/jobs/{job_id}/segments/{sid}/evidence")
def evidence(job_id: str, sid: str):
    result = _result_or_409(_job_or_404(job_id))
    seg = next((s for s in result["segments"] if s["id"] == sid), None) if SEG_RE.match(sid) else None
    if seg is None:
        raise ApiError(404, "NOT_FOUND", "구간을 찾을 수 없습니다.")
    f = JOBS_DIR / job_id / "result" / "evidence" / f"{sid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    why = ("이 구간은 점수가 낮아 근거를 계산하지 않았습니다." if seg["evidence_status"] == "not_computed"
           else "이 구간은 분석하지 못해 근거가 없습니다." if seg["score"] is None
           else "근거를 제공할 수 없습니다.")
    return {"segment_id": sid, "evidence_status": "unavailable", "method": "frame_mask", "frames": [],
            "summary": why, "limitations": []}


@app.get("/api/v1/jobs/{job_id}/video")
def video(job_id: str, request: Request):
    j = _job_or_404(job_id)
    path = JOBS_DIR / job_id / f"input.{j['ext']}"
    media = {"mp4": "video/mp4", "mov": "video/quicktime", "webm": "video/webm"}[j["ext"]]
    size = path.stat().st_size
    rng = request.headers.get("range")
    if not rng:
        return FileResponse(path, media_type=media, headers={"Accept-Ranges": "bytes"})
    m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
    if not m or (not m.group(1) and not m.group(2)):
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    if m.group(1):
        start = int(m.group(1))
        end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
    else:  # bytes=-N (마지막 N바이트)
        start, end = max(0, size - int(m.group(2))), size - 1
    if start >= size or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start + 1)
    return Response(data, status_code=206, media_type=media,
                    headers={"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})


@app.get("/api/v1/jobs/{job_id}/assets/{asset_id}")
def asset(job_id: str, asset_id: str):
    _job_or_404(job_id)
    if not ASSET_RE.match(asset_id):
        raise ApiError(404, "NOT_FOUND", "이미지를 찾을 수 없습니다.")
    f = JOBS_DIR / job_id / "result" / "assets" / f"{asset_id}.png"
    if not f.is_file():
        raise ApiError(404, "NOT_FOUND", "이미지를 찾을 수 없습니다.")
    return FileResponse(f, media_type="image/png")


@app.delete("/api/v1/jobs/{job_id}", status_code=204)
def delete_job(job_id: str):
    """영상·결과·근거 이미지를 모두 지운다. 분석 중인 작업은 끝난 뒤에 지울 수 있다."""
    j = _job_or_404(job_id)
    if j["status"] in ("queued", "running"):
        raise ApiError(409, "RESULT_NOT_READY", "분석 중인 작업은 끝난 뒤에 삭제할 수 있습니다.", True)
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    db.delete(job_id)
    return Response(status_code=204)


@app.get("/api/v1/health")
def health():
    from backend.config import PREDICTOR
    return {"ok": True, "predictor": PREDICTOR, "queue": worker.queue_size()}
