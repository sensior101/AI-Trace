"""render_mix / frame_labels 단위 테스트. 실제 데이터 없이 단색 합성 영상으로 검사한다."""
import subprocess

import av
import numpy as np
import pytest

from data.common import FPS, HEIGHT, WIDTH, ffmpeg_exe
from data.render import frame_labels, render_mix
from tests.test_contracts import validate_manifest_entry

COLORS = {"real_red": (255, 0, 0), "ai_blue": (0, 0, 255), "real_green": (0, 255, 0)}


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    d = tmp_path_factory.mktemp("src")
    paths = {}
    for name, rgb in COLORS.items():
        p = d / f"{name}.mp4"
        hexc = "0x%02x%02x%02x" % rgb
        subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i",
                        f"color=c={hexc}:s={WIDTH}x{HEIGHT}:r={FPS}:d=6", "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", str(p)], check=True)
        paths[name] = p
    return paths


ENTRY = {"video_id": "t_mix_00001", "split": "train", "duration_s": 7.625, "fps": FPS, "control": None,
         "sources": [{"id": "real_red", "src_start_s": 1.0, "start_s": 0.0, "end_s": 2.5, "label": 0},
                     {"id": "ai_blue", "src_start_s": 0.0, "start_s": 2.5, "end_s": 5.125, "label": 1},
                     {"id": "real_green", "src_start_s": 0.5, "start_s": 5.125, "end_s": 7.625, "label": 0}],
         "generator_ids": ["g"], "seed": 1}


def _decode(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="rgb24").astype(float) for f in c.decode(video=0)]


def test_entry_is_valid_contract():
    validate_manifest_entry(ENTRY)


@pytest.mark.parametrize("crf", [None, 35])
def test_render_frame_count_and_boundaries(sources, tmp_path, crf):
    out = render_mix(ENTRY, crf, tmp_path / "m.mp4", source_paths=sources)
    frames = _decode(out)
    assert len(frames) == round(ENTRY["duration_s"] * FPS)
    for p in ENTRY["sources"]:
        want = np.array(COLORS[p["id"]], dtype=float)
        a, b = round(p["start_s"] * FPS), round(p["end_s"] * FPS)
        for k in (a, b - 1):  # 조각의 첫·마지막 프레임 색이 그 원본 색이어야 한다
            assert np.abs(frames[k].mean(axis=(0, 1)) - want).max() < 40, (p["id"], k)


def test_render_is_deterministic(sources, tmp_path):
    a = render_mix(ENTRY, 28, tmp_path / "a.mp4", source_paths=sources).read_bytes()
    b = render_mix(ENTRY, 28, tmp_path / "b.mp4", source_paths=sources).read_bytes()
    assert a == b


def test_frame_labels_half_open():
    t = [0.0, 2.499, 2.5, 5.124, 5.125, 7.624, 7.625, -0.1]
    assert frame_labels(ENTRY, t).tolist() == [0, 0, 1, 1, 0, 0, -1, -1]
