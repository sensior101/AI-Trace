"""raw 영상을 같은 규격으로 정규화한다: 16:9 중앙 크롭, 320×180, 8fps, H.264 CRF 18, 음성 제거, 최대 20초.

실제와 AI에 **똑같은 ffmpeg 명령**을 쓴다. 다시 실행하면 이미 처리한 것은 건너뛴다.
결과 메타데이터는 raw/normalized_meta.jsonl 에 누적되고, build_sources.py가 이를 읽는다.

    uv run python -m data.normalize            # 처리 후 raw 원본 삭제
    uv run python -m data.normalize --keep-raw
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from data.common import (CRF_SOURCE, FPS, HEIGHT, MAX_SOURCE_S, RAW, SOURCES_DIR, WIDTH, ffmpeg_exe, probe,
                         read_jsonl, write_jsonl)

META = RAW / "normalized_meta.jsonl"
VF = (f"fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=area,"
      f"crop={WIDTH}:{HEIGHT},setsar=1")


def ffmpeg_cmd(src: Path, dst: Path) -> list[str]:
    return [ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), "-t", str(MAX_SOURCE_S),
            "-vf", VF, "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF_SOURCE),
            "-pix_fmt", "yuv420p", "-g", str(FPS * 2), "-movflags", "+faststart", str(dst)]


def safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


def discover() -> list[dict]:
    """raw에 있는 영상을 (source_id, label, generator, origin, path)로 나열."""
    items = []
    gv = RAW / "genvideo_val" / "GenVideo-Val" / "Fake"
    if gv.exists():
        for p in sorted(gv.glob("*/*")):
            if p.suffix.lower() in (".mp4", ".mov") and not p.name.endswith(".part"):
                gen = p.parent.name
                items.append({"source_id": f"ai_{safe_id(gen)}_{safe_id(p.stem)}", "label": 1, "generator_id": gen,
                              "origin": "GenVideo-Val (DeMamba)", "license": "research benchmark (DeMamba, arXiv:2405.19707)",
                              "raw": p})
    kin = RAW / "kinetics" / "clips"
    if kin.exists():
        for p in sorted(kin.glob("*.mp4")):
            items.append({"source_id": f"real_k400_{safe_id(p.stem)}", "label": 0, "generator_id": None,
                          "origin": "Kinetics-400 val", "license": "Kinetics-400 (YouTube, research use; annotations CC BY 4.0)",
                          "raw": p})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--min-duration", type=float, default=1.0)
    args = ap.parse_args()

    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    meta = {r["source_id"]: r for r in read_jsonl(META)}
    skipped, failed, done = 0, [], 0
    for it in discover():
        sid, raw = it["source_id"], it["raw"]
        dst = SOURCES_DIR / f"{sid}.mp4"
        if sid in meta and dst.exists():
            skipped += 1
            if not args.keep_raw:
                raw.unlink(missing_ok=True)
            continue
        try:
            nat = probe(raw)
            if nat["fps"] < 8:
                failed.append((sid, f"fps {nat['fps']} < 8"))
                continue
            if nat["duration_s"] and nat["duration_s"] < args.min_duration:
                failed.append((sid, f"길이 {nat['duration_s']:.2f}s < {args.min_duration}s"))
                continue
            subprocess.run(ffmpeg_cmd(raw, dst), check=True, capture_output=True)
            out = probe(dst)
            n_frames = round(out["duration_s"] * FPS)
            if n_frames < FPS * args.min_duration:
                dst.unlink(missing_ok=True)
                failed.append((sid, f"정규화 후 프레임 부족 ({n_frames})"))
                continue
        except subprocess.CalledProcessError as e:
            dst.unlink(missing_ok=True)
            failed.append((sid, (e.stderr or b"").decode(errors="ignore")[-200:]))
            continue
        except Exception as e:  # noqa: BLE001 - 깨진 영상은 기록만 하고 넘어간다
            dst.unlink(missing_ok=True)
            failed.append((sid, repr(e)[-200:]))
            continue
        meta[sid] = {k: v for k, v in it.items() if k != "raw"} | {
            "path": f"sources/{sid}.mp4", "duration_s": round(out["duration_s"], 3),
            "native_fps": nat["fps"], "native_size": [nat["width"], nat["height"]],
            "raw_name": raw.name,
        }
        write_jsonl(META, meta.values())
        done += 1
        if not args.keep_raw:
            raw.unlink(missing_ok=True)
        if done % 25 == 0:
            print(f"[normalize] {done}개 처리", flush=True)
    print(f"[normalize] 새로 {done}, 건너뜀 {skipped}, 실패 {len(failed)}, 누적 {len(meta)}")
    for sid, why in failed:
        print(f"  실패 {sid}: {why}", file=sys.stderr)


if __name__ == "__main__":
    main()
