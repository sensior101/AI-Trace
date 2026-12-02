"""학습·추론 공용 전처리. **학습과 추론이 반드시 같은 함수를 쓴다.**

1) normalize_video: 임의의 업로드 영상을 학습 데이터와 같은 규격(8fps, 16:9 → 가운데 2/3 → 320×180)으로 맞춘다.
   (학습용 원본은 data/normalize.py가 이미 이 규격으로 만들어 두었다.)
2) sample_frames: PTS 기준 4fps 격자(0, 0.25, 0.5, ...)마다 그 시각에 화면에 떠 있는 프레임을 고른다.
   디코딩 못 한 시각은 valid=False.
3) to_clip_tensor: 320×180 → 224×224로 늘려(squash) CLIP 정규화. 가로세로 비율은 모든 영상에 똑같이 바뀐다.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_FPS = 4
CLIP_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def normalize_video(src: str | Path, dst: str | Path, crf: int = 18) -> Path:
    """업로드 영상을 학습 규격으로 변환한다(확대가 필요해도 허용). 실패하면 ValueError("UNDECODABLE: ...")."""
    from data.normalize import VF
    from data.common import ffmpeg_exe

    dst = Path(dst)
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), "-vf", VF, "-an", "-c:v", "libx264",
           "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", str(dst)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        raise ValueError("UNDECODABLE: " + r.stderr.decode(errors="ignore")[-200:])
    return dst


def sample_frames(path: str | Path, fps: int = SAMPLE_FPS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times[T] float32, frames[T,H,W,3] uint8, valid[T] bool). times = k/fps, k = 0..ceil(dur*fps)-1."""
    import av

    pts, imgs = [], []
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        dur = float(c.duration) / 1e6 if c.duration else (float(st.duration * st.time_base) if st.duration else 0.0)
        for f in c.decode(video=0):
            if f.pts is None:
                continue
            pts.append(float(f.pts * f.time_base))
            imgs.append(f.to_ndarray(format="rgb24"))
    if not imgs:
        raise ValueError("UNDECODABLE: 프레임 없음")
    pts = np.array(pts)
    t0 = pts.min()
    pts -= t0
    frame_dur = np.median(np.diff(pts)) if len(pts) > 1 else 1.0 / 8
    dur = max(dur, pts.max() + frame_dur)
    n = int(np.ceil(dur * fps - 1e-6))
    times = np.arange(n, dtype=np.float32) / fps
    h, w, _ = imgs[0].shape
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    order = np.argsort(pts)
    pts, imgs = pts[order], [imgs[i] for i in order]
    for i, t in enumerate(times):
        j = np.searchsorted(pts, t + 1e-4, side="right") - 1  # t에 화면에 떠 있는 프레임
        if j >= 0 and t - pts[j] <= 2.5 * frame_dur:  # 너무 오래된 프레임이면(디코딩 구멍) 무효
            frames[i] = imgs[j]
            valid[i] = True
    return times, frames, valid


def to_clip_tensor(frames: np.ndarray):
    """[T,H,W,3] uint8 → torch [T,3,224,224] float (CLIP 정규화)."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(CLIP_SIZE, CLIP_SIZE), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    return (x - mean) / std
