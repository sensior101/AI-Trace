"""predict()가 계약(AnalysisResult·Evidence)을 지키는지 검사한다.

학습된 체크포인트 없이 돌도록 무작위 초기화 모델을 쓰고, CPU에서 GPU 락 없이 실행한다.
점수 값 자체는 의미가 없고 형식·근거 파일·경계 처리만 본다.
"""
import contextlib
import json
import subprocess

import pytest
import torch

import ml.infer as infer
from data.common import ffmpeg_exe
from ml.models import build
from tests.test_contracts import validate_analysis_result, validate_evidence


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "clip.mp4"
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=4.4",
                    "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


@pytest.fixture(scope="module")
def patched():
    import tools.gpu_lock as gl
    from ml.features import FrameEncoder

    torch.manual_seed(0)
    model = build("B1")
    with torch.no_grad():
        model.out[1].bias.fill_(3.0)  # 점수를 높게 만들어 근거·히트맵 경로까지 타게 한다
    mp = pytest.MonkeyPatch()
    mp.setattr(infer, "load_model", lambda name=None: (model.eval(), 1.0, "test-random"))
    mp.setattr(infer, "_encoder", lambda device="cpu": FrameEncoder(device="cpu"))
    mp.setattr(gl, "try_gpu_lock", lambda owner: contextlib.nullcontext(False))
    yield
    mp.undo()


def test_predict_contract(video, tmp_path, patched):
    stages = []
    res = infer.predict(video, tmp_path, lambda s, p: stages.append((s, p)))
    res["job_id"], res["video_url"] = "x", "/api/v1/jobs/x/video"
    validate_analysis_result(res)
    assert len(res["segments"]) == 5 and res["segments"][-1]["end_s"] == pytest.approx(4.4, abs=0.05)
    assert [s for s, _ in stages][0] == "decoding" and stages[-1][0] == "saving"
    ready = [s for s in res["segments"] if s["evidence_status"] == "ready"]
    assert ready, "점수를 높게 만들었으니 근거가 있어야 한다"
    for s in res["segments"]:
        f = tmp_path / "evidence" / f"{s['id']}.json"
        if s["evidence_status"] == "not_computed":
            assert not f.exists()
            continue
        ev = json.loads(f.read_text(encoding="utf-8"))
        validate_evidence(ev)
        for fr in ev["frames"]:
            assert (tmp_path / "assets" / f"{fr['image_asset_id']}.png").exists()
            if fr["heatmap_asset_id"]:
                assert (tmp_path / "assets" / f"{fr['heatmap_asset_id']}.png").exists()
            assert s["start_s"] - 0.5 - 1e-6 <= fr["time_s"] <= s["start_s"] + 1.25 + 1e-6  # 창 안의 시각


def test_undecodable(tmp_path, patched):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video" * 50)
    with pytest.raises(ValueError, match="UNDECODABLE"):
        infer.predict(bad, tmp_path / "out")
