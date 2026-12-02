"""API 테스트: 정상 흐름, 오류 코드, Range, 경로 조작. 모든 응답을 계약 스키마로 검사한다.

스텁 예측기와 임시 폴더를 쓰므로 실제 데이터·GPU 없이 돈다.
"""
import importlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="aitrace_api_"))
os.environ["AITRACE_JOBS_DIR"] = str(_TMP / "jobs")
os.environ["AITRACE_DB"] = str(_TMP / "jobs.db")
os.environ["AITRACE_PREDICTOR"] = "stub"
for m in [m for m in sys.modules if m.startswith("backend") and not m.startswith("backend.tests")]:
    del sys.modules[m]

from fastapi.testclient import TestClient  # noqa: E402

from data.common import ffmpeg_exe  # noqa: E402
from tests.test_contracts import _validator, validate_analysis_result, validate_evidence  # noqa: E402

app_mod = importlib.import_module("backend.app")


def _video(path: Path, seconds: float, fmt_args=()):
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc=s=320x180:r=8:d={seconds}", *fmt_args, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def client():
    with TestClient(app_mod.app) as c:
        yield c


@pytest.fixture(scope="module")
def vids(tmp_path_factory):
    d = tmp_path_factory.mktemp("v")
    return {"ok": _video(d / "ok.mp4", 9.5), "short": _video(d / "short.mp4", 1.0),
            "webm": _video(d / "ok.webm", 3.0, ("-c:v", "libvpx-vp9", "-b:v", "200k"))}


def _upload(client, path: Path, name: str | None = None):
    with open(path, "rb") as f:
        return client.post("/api/v1/jobs", files={"file": (name or path.name, f, "application/octet-stream")})


def _err_ok(r, status, code):
    assert r.status_code == status, r.text
    _validator("error.schema.json").validate(r.json())
    assert r.json()["error"]["code"] == code


def _wait(client, job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/api/v1/jobs/{job_id}").json()
        _validator("job_status.schema.json").validate(st)
        if st["status"] in ("completed", "partial", "failed"):
            return st
        time.sleep(0.2)
    raise TimeoutError


@pytest.fixture(scope="module")
def done_job(client, vids):
    r = _upload(client, vids["ok"])
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    st = _wait(client, job_id)
    assert st["result_ready"], st
    return job_id


def test_full_flow(client, done_job):
    res = client.get(f"/api/v1/jobs/{done_job}/result").json()
    validate_analysis_result(res)
    assert res["job_id"] == done_job and res["video_url"].endswith("/video")
    assert abs(res["duration_s"] - 9.5) < 0.2 and len(res["segments"]) == 10
    for s in res["segments"]:
        ev = client.get(f"/api/v1/jobs/{done_job}/segments/{s['id']}/evidence")
        assert ev.status_code == 200
        validate_evidence(ev.json())
        for fr in ev.json()["frames"]:
            for aid in (fr["image_asset_id"], fr["heatmap_asset_id"]):
                if aid:
                    a = client.get(f"/api/v1/jobs/{done_job}/assets/{aid}")
                    assert a.status_code == 200 and a.headers["content-type"] == "image/png"


def test_webm_accepted(client, vids):
    r = _upload(client, vids["webm"])
    assert r.status_code == 202, r.text
    assert _wait(client, r.json()["job_id"])["result_ready"]


def test_unsupported_extension(client, vids):
    _err_ok(_upload(client, vids["ok"], "clip.avi"), 415, "UNSUPPORTED_VIDEO")


def test_fake_video_content(client, tmp_path):
    p = tmp_path / "fake.mp4"
    p.write_bytes(b"this is not a video" * 100)
    _err_ok(_upload(client, p), 415, "UNSUPPORTED_VIDEO")


def test_too_short(client, vids):
    _err_ok(_upload(client, vids["short"]), 422, "INVALID_DURATION")


def test_too_large(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "MAX_BYTES", 1000)
    p = tmp_path / "big.mp4"
    p.write_bytes(b"\0" * 5000)
    _err_ok(_upload(client, p), 413, "FILE_TOO_LARGE")


def test_missing_file_field(client):
    _err_ok(client.post("/api/v1/jobs"), 400, "BAD_REQUEST")


def test_not_found(client):
    _err_ok(client.get("/api/v1/jobs/00000000-0000-0000-0000-000000000000"), 404, "NOT_FOUND")
    _err_ok(client.get("/api/v1/jobs/not-a-uuid/result"), 404, "NOT_FOUND")


def test_result_not_ready(client, vids, monkeypatch):
    from backend import db
    r = _upload(client, vids["ok"])
    job_id = r.json()["job_id"]
    _wait(client, job_id)
    db.update(job_id, status="running")  # 미완료 상태 흉내
    _err_ok(client.get(f"/api/v1/jobs/{job_id}/result"), 409, "RESULT_NOT_READY")
    _err_ok(client.get(f"/api/v1/jobs/{job_id}/segments/s0/evidence"), 409, "RESULT_NOT_READY")


def test_unknown_segment(client, done_job):
    _err_ok(client.get(f"/api/v1/jobs/{done_job}/segments/s999/evidence"), 404, "NOT_FOUND")
    _err_ok(client.get(f"/api/v1/jobs/{done_job}/segments/..%2Fx/evidence"), 404, "NOT_FOUND")


@pytest.mark.parametrize("asset_id", ["..%2F..%2Fjobs.db", "frame_s0_00025.png", "FRAME", "nope_123"])
def test_asset_path_traversal_blocked(client, done_job, asset_id):
    r = client.get(f"/api/v1/jobs/{done_job}/assets/{asset_id}")
    assert r.status_code == 404


def test_video_range(client, done_job):
    full = client.get(f"/api/v1/jobs/{done_job}/video")
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4"
    size = len(full.content)
    r = client.get(f"/api/v1/jobs/{done_job}/video", headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == full.content[10:20]
    assert r.headers["content-range"] == f"bytes 10-19/{size}"
    r = client.get(f"/api/v1/jobs/{done_job}/video", headers={"Range": "bytes=-5"})
    assert r.status_code == 206 and r.content == full.content[-5:]
    assert client.get(f"/api/v1/jobs/{done_job}/video", headers={"Range": f"bytes={size + 10}-"}).status_code == 416


def test_unknown_path_is_json_error(client):
    _err_ok(client.get("/api/v1/nothing"), 404, "NOT_FOUND")


def test_delete(client, vids):
    r = _upload(client, vids["ok"])
    job_id = r.json()["job_id"]
    _wait(client, job_id)
    from backend.config import JOBS_DIR
    assert (JOBS_DIR / job_id).exists()
    assert client.delete(f"/api/v1/jobs/{job_id}").status_code == 204
    assert not (JOBS_DIR / job_id).exists()
    for path in ("", "/result", "/video", "/segments/s0/evidence"):
        _err_ok(client.get(f"/api/v1/jobs/{job_id}{path}"), 404, "NOT_FOUND")
    _err_ok(client.delete(f"/api/v1/jobs/{job_id}"), 404, "NOT_FOUND")


def test_delete_running_refused(client, vids):
    from backend import db
    r = _upload(client, vids["ok"])
    job_id = r.json()["job_id"]
    _wait(client, job_id)
    db.update(job_id, status="running")
    _err_ok(client.delete(f"/api/v1/jobs/{job_id}"), 409, "RESULT_NOT_READY")
