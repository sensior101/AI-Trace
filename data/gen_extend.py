"""AI 연장 영상 만들기: 실제 영상의 끝 부분을 이어받아 오픈 생성 모델이 뒤를 생성한다 (Wan 2.1 VACE 1.3B).

실전에서 놓친 유형이 "실제 촬영본 → 같은 장면을 AI로 연장"이다(Higgsfield 등 image-to-video 연장).
기존 혼합 영상은 서로 다른 장면을 이어 붙여서, 장면이 바뀌는 곳만 보면 경계를 찾을 수 있었다.
여기서는 장면·색감·구도가 그대로 이어지고 생성 여부만 바뀌는 학습 예시를 만든다.

- 원본: v3 실제(OpenVid-HD·GenBuster) 중 train·val split만. 연장 클립은 원본 실제 영상의 split을 따른다(시험 세트 누수 없음).
- 이어받기: 원본에서 시각 T 직전 CTX 프레임(16fps)을 조건으로 주고 뒤 프레임을 생성한다.
  정규화(data.normalize)와 같은 크롭(16:9 → 가운데 2/3)을 먼저 적용해, 이어 붙였을 때 화면 배율이 맞게 한다.
- 출력: raw/modern/ext/<id>.mp4 (생성 부분만, 624×352 16fps) + ext.jsonl(원본 id, T).
  data.gen_extend --register 가 sources(ai_ext_*)와 혼합 영상(v3_*_ext_*: 실제 ... T까지 → 연장 클립 → ...)을 추가한다.

    uv run python -m data.gen_extend --prepare      # 가중치 준비(텍스트 임베딩 미리 계산 후 텍스트 인코더 삭제)
    uv run python -m data.gen_extend --n 300        # 생성(이어서 가능)
    uv run python -m data.gen_extend --register     # sources·manifest 추가
    uv run python -m data.gen_extend --cleanup      # 가중치 삭제
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

from data.common import DATA, FPS, LOGS, RAW, SOURCES_DIR, SOURCES_JSONL, ffmpeg_exe, read_jsonl

REPO_ID = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
MODEL_DIR = DATA / "models" / "wan21_vace_1.3b_bf16"
EMB = MODEL_DIR / "prompt_embeds.pt"
OUT = RAW / "modern" / "ext"
LIST = OUT / "ext.jsonl"
W, H = 480, 272          # 16:9에 가깝고 16의 배수 (8GB VRAM 안에서 클립당 수 분)
GEN_FPS = 16
NUM_FRAMES = 49          # 4k+1, 약 3초
CTX = 13                 # 연장·앞 삽입: 조건으로 주는 실제 프레임(약 0.8초) → 생성 36프레임(약 2.25초)
CTX_MID = 9              # 중간 삽입: 앞뒤 각 9프레임(약 0.56초) → 생성 31프레임(약 1.9초)
MODES = ("ext", "pre", "mid")  # 연장(실제→AI), 앞 삽입(AI→실제), 중간 삽입(실제→AI→실제)
ZOOM = 1.5               # data.normalize 와 같은 크롭

GENRE_PROMPT = {
    "people": "people moving naturally in the same scene",
    "animal": "the animal moving naturally in the same scene",
    "object": "objects and the scene continuing naturally",
    "nature": "the natural landscape continuing with natural motion",
    "other": "the scene continuing naturally",
}
PROMPT = "the same real video, same scene, same camera and lighting, {g}, realistic footage, smooth motion"
NEG = ("cartoon, anime, illustration, painting, text, watermark, logo, subtitles, blurry, low quality, "
       "deformed, extra limbs, static frame, scene cut")


def prepare():
    import torch
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
    from safetensors.torch import load_file, save_file

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(REPO_ID)
    small = [f for f in files if not f.endswith(".safetensors") and not f.startswith("assets/")]
    snapshot_download(REPO_ID, allow_patterns=small, local_dir=MODEL_DIR)
    tmp = DATA / "models" / "_tmp_dl"
    for f in sorted(x for x in files if x.endswith(".safetensors")):
        dst = MODEL_DIR / f
        if dst.exists() or (f.startswith("text_encoder/") and EMB.exists()):
            continue
        t0 = time.time()
        p = hf_hub_download(REPO_ID, f, local_dir=tmp)
        if f.startswith("transformer/"):  # fp32 → bf16 (7.2GB → 3.6GB)
            sd = load_file(p)
            sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
            dst.parent.mkdir(parents=True, exist_ok=True)
            save_file(sd, str(dst), metadata={"format": "pt"})
            del sd
        else:  # 텍스트 인코더(이미 bf16)·VAE는 그대로
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(p, dst)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[ext] {f} ({dst.stat().st_size / 1e9:.2f}GB, {time.time() - t0:.0f}s)", flush=True)
    if not EMB.exists():
        encode_prompts()


def encode_prompts():
    """프롬프트는 장르별 몇 개뿐이라 미리 임베딩해 두고 텍스트 인코더(11GB)를 지운다."""
    import torch
    from accelerate import cpu_offload
    from transformers import AutoTokenizer, UMT5EncoderModel
    from diffusers import WanVACEPipeline

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(MODEL_DIR, subfolder="text_encoder", torch_dtype=torch.bfloat16)
    cpu_offload(te, execution_device=torch.device("cuda"))
    pipe = WanVACEPipeline.__new__(WanVACEPipeline)  # encode_prompt만 쓴다
    pipe.tokenizer, pipe.text_encoder = tok, te
    out = {}
    with torch.no_grad():
        for g, text in list(GENRE_PROMPT.items()) + [("__neg__", None)]:
            s = NEG if g == "__neg__" else PROMPT.format(g=text)
            e = pipe._get_t5_prompt_embeds(prompt=s, device=torch.device("cuda"), dtype=torch.bfloat16)
            out[g] = e.cpu()
    torch.save(out, EMB)
    del te
    shutil.rmtree(MODEL_DIR / "text_encoder", ignore_errors=True)
    print(f"[ext] 프롬프트 임베딩 {len(out)}개 저장, 텍스트 인코더 삭제", flush=True)


def gen_len(mode: str) -> int:
    return NUM_FRAMES - (2 * CTX_MID if mode == "mid" else CTX)


def pick_sources(n: int, seed: int = 20261204) -> list[dict]:
    """세 유형을 번갈아 배정한다. 시각은 정규화된 source 기준(정규화는 원본 0초부터 자르므로 원본 시각과 같다).
    ext: 실제 [.., t) 뒤에 AI / pre: AI 뒤에 실제 [t, ..) / mid: 실제 [.., t) + AI + 실제 [t2, ..)."""
    meta = {m["source_id"]: m for m in read_jsonl(RAW / "normalized_meta.jsonl")}
    pool = [s for s in read_jsonl(SOURCES_JSONL)
            if s["source_id"].startswith(("real_ovhd_", "real_gbr_")) and s["split"] in ("train", "val")
            and s["duration_s"] >= 4.0 and s["source_id"] in meta]
    rng = random.Random(seed)
    rng.shuffle(pool)
    out = []
    for s in pool:
        raw = raw_path(meta[s["source_id"]])
        if raw is None:
            continue
        mode = MODES[len(out) % 3]
        dur = min(s["duration_s"], 20.0)
        g = gen_len(mode) / GEN_FPS
        if mode == "ext":    # 실제 최소 2초가 앞에
            t = rng.uniform(2.0, dur)
        elif mode == "pre":  # 실제 최소 2초가 뒤에
            t = rng.uniform(CTX / GEN_FPS, dur - 2.0)
        else:                # 앞 최소 1.5초, 뒤 최소 1초
            if dur - g - 1.0 < 1.5:
                continue
            t = rng.uniform(1.5, dur - g - 1.0)
        x = {"id": f"ext_{len(out):04d}", "mode": mode, "real_id": s["source_id"], "split": s["split"],
             "genre": s["genre"], "raw": raw.relative_to(DATA).as_posix(), "t_s": round(t, 3),
             "seed": rng.randrange(1 << 31)}
        if mode == "mid":
            x["t2_s"] = round(t + g, 4)
        out.append(x)
        if len(out) == n:
            break
    return out


def raw_path(m: dict) -> Path | None:
    sub = "openvid_hd" if m["source_id"].startswith("real_ovhd_") else "genbuster_real"
    p = RAW / "modern_bench" / sub / m["raw_name"]
    return p if p.exists() else None


def read_frames(raw: Path, t0: float, n: int):
    """원본 t0부터 16fps로 n프레임을 정규화와 같은 크롭으로 W×H로 읽는다."""
    from PIL import Image
    vf = (f"fps={GEN_FPS},crop=w='min(iw,ih*16/9)':h='min(ih,iw*9/16)',"
          f"crop=w='iw/{ZOOM}':h='ih/{ZOOM}',scale={W}:{H}:flags=area,setsar=1")
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-ss", f"{max(0.0, t0):.4f}", "-i", str(raw),
                        "-t", f"{(n + 1) / GEN_FPS:.4f}", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       capture_output=True, check=True)
    k = len(r.stdout) // (W * H * 3)
    return [Image.frombytes("RGB", (W, H), r.stdout[i * W * H * 3:(i + 1) * W * H * 3]) for i in range(k)][:n]


def build_input(x: dict, gray, keep, gen):
    """(video, mask, 생성 프레임 slice). 조건 프레임은 keep(0), 생성할 프레임은 gen(255)."""
    raw = DATA / x["raw"]
    if x["mode"] == "ext":
        ctx = read_frames(raw, x["t_s"] - CTX / GEN_FPS, CTX)
        if len(ctx) < CTX:
            return None
        return ctx + [gray] * (NUM_FRAMES - CTX), [keep] * CTX + [gen] * (NUM_FRAMES - CTX), slice(CTX, None)
    if x["mode"] == "pre":
        ctx = read_frames(raw, x["t_s"], CTX)
        if len(ctx) < CTX:
            return None
        g = NUM_FRAMES - CTX
        return [gray] * g + ctx, [gen] * g + [keep] * CTX, slice(0, g)
    a = read_frames(raw, x["t_s"] - CTX_MID / GEN_FPS, CTX_MID)
    b = read_frames(raw, x["t2_s"], CTX_MID)
    if len(a) < CTX_MID or len(b) < CTX_MID:
        return None
    g = NUM_FRAMES - 2 * CTX_MID
    return (a + [gray] * g + b, [keep] * CTX_MID + [gen] * g + [keep] * CTX_MID, slice(CTX_MID, CTX_MID + g))


def generate(n: int, steps: int, limit: int | None = None):
    import torch
    from PIL import Image
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline
    from diffusers.utils import export_to_video
    from tools.gpu_lock import gpu_lock

    OUT.mkdir(parents=True, exist_ok=True)
    items = pick_sources(n)
    LIST.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    todo = [x for x in items if not (OUT / f"{x['id']}.mp4").exists()][:limit]
    print(f"[ext] 생성 {len(todo)}개 (전체 {len(items)}, 유형 {MODES} 번갈아)", flush=True)
    if not todo:
        return
    embs = torch.load(EMB)
    with gpu_lock("data:gen_extend"):
        vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanVACEPipeline.from_pretrained(MODEL_DIR, vae=vae, text_encoder=None, torch_dtype=torch.bfloat16)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
        pipe.to("cuda")
        pipe.vae.enable_tiling()
        gray = Image.new("RGB", (W, H), (128, 128, 128))
        keep, gen = Image.new("L", (W, H), 0), Image.new("L", (W, H), 255)
        t_all = time.time()
        for k, x in enumerate(todo, 1):
            t0 = time.time()
            try:
                inp = build_input(x, gray, keep, gen)
            except subprocess.CalledProcessError as e:
                print("[ext] 건너뜀", x["id"], e.stderr[:200], flush=True)
                continue
            if inp is None:
                print("[ext] 건너뜀(프레임 부족)", x["id"], flush=True)
                continue
            video, mask, keep_slice = inp
            pe = embs.get(x["genre"], embs["other"]).to("cuda")
            g = torch.Generator("cpu").manual_seed(x["seed"])
            out = pipe(video=video, mask=mask, prompt_embeds=pe, negative_prompt_embeds=embs["__neg__"].to("cuda"),
                       height=H, width=W, num_frames=NUM_FRAMES, num_inference_steps=steps, guidance_scale=5.0,
                       generator=g).frames[0]
            tmp = OUT / f"{x['id']}.tmp.mp4"
            export_to_video(list(out[keep_slice]), str(tmp), fps=GEN_FPS)  # 생성된 부분만
            tmp.replace(OUT / f"{x['id']}.mp4")
            el = time.time() - t_all
            print(f"[ext] {k}/{len(todo)} {x['id']}({x['mode']}) {time.time() - t0:.0f}s · "
                  f"남은 시간 약 {el / k * (len(todo) - k) / 60:.0f}분", flush=True)


ORIGIN = {"ext": "실제 영상 뒤 연장", "pre": "실제 영상 앞에 삽입", "mid": "실제 영상 중간 구간 교체"}


def register(n_mix: int, seed: int = 20261204):
    """생성 클립을 sources(ai_ext_*)로 정규화하고 혼합 영상 v3_<split>_ext_* 를 manifest에 추가한다.
    혼합 영상의 AI 부분은 반드시 같은 장면의 실제 영상과 맞닿는다(유형에 따라 앞·뒤·양쪽)."""
    from data.common import MANIFEST, SPLITS, write_jsonl
    from data.make_manifest import Builder, q

    items = [x for x in read_jsonl(LIST) if (OUT / f"{x['id']}.mp4").exists()]
    by_id = {s["source_id"]: s for s in read_jsonl(SOURCES_JSONL)}
    vf = f"fps={FPS},scale=320:180:flags=area,setsar=1"  # 크롭은 생성 전에 이미 적용했다
    for x in items:
        sid = f"ai_{x['id']}"
        dst = SOURCES_DIR / f"{sid}.mp4"
        if not dst.exists():
            subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(OUT / f"{x['id']}.mp4"), "-vf", vf, "-an",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                            "-g", str(FPS * 2), "-movflags", "+faststart", str(dst)], check=True)
        by_id[sid] = {"source_id": sid, "label": 1, "path": f"sources/{sid}.mp4",
                      "duration_s": gen_len(x["mode"]) / GEN_FPS,
                      "origin": f"직접 생성: Wan 2.1 VACE 1.3B ({ORIGIN[x['mode']]})", "origin_url": None,
                      "license": "Apache-2.0 (Wan 2.1)", "generator_id": "Wan21VACE_ext",
                      "genre": x["genre"], "native_fps": GEN_FPS, "native_size": [W, H], "split": x["split"],
                      "ext_mode": x["mode"], "ext_of": x["real_id"], "ext_at_s": x["t_s"]}
    write_jsonl(SOURCES_JSONL, sorted(by_id.values(), key=lambda r: r["source_id"]))

    old = [r for r in read_jsonl(MANIFEST) if "_ext_" not in r["video_id"]]
    rng = random.Random(seed)
    rows = []
    for split in ("train", "val"):
        ext = [x for x in items if x["split"] == split]
        if not ext:
            continue
        reals = [s for s in by_id.values() if s["split"] == split
                 and s["source_id"].startswith(("real_ovhd_", "real_gbr_", "real_phone_"))]
        b = Builder(reals, rng)
        n = round(n_mix * len(ext) / len(items))
        for i in range(n):
            x = ext[i % len(ext)]
            real = by_id[x["real_id"]]
            rdur = q(min(real["duration_s"], 20.0))
            ai = by_id[f"ai_{x['id']}"]
            pieces, t = [], 0.0

            def add(sid, s0, length, lab):
                nonlocal t
                pieces.append({"id": sid, "src_start_s": q(s0), "start_s": t, "end_s": round(t + q(length), 4),
                               "label": lab})
                t = pieces[-1]["end_s"]

            def other():
                p = b.piece(rng.choice(reals), t, rng.uniform(2, 6))
                if p:
                    pieces.append(p)
                    return p["end_s"]
                return t

            if rng.random() < 0.3:  # 앞에 다른 장면 실제 조각
                t = other()
            if x["mode"] in ("ext", "mid"):
                L = min(x["t_s"], rng.uniform(1.5, 8.0))
                add(real["source_id"], x["t_s"] - L, L, 0)
            add(ai["source_id"], 0.0, ai["duration_s"], 1)
            if x["mode"] in ("pre", "mid"):
                s0 = x["t_s"] if x["mode"] == "pre" else x["t2_s"]
                L = min(rdur - s0, rng.uniform(1.0, 8.0))
                if L >= 0.5:
                    add(real["source_id"], s0, L, 0)
            if rng.random() < 0.3:  # 뒤에 다른 장면 실제 조각
                t = other()
            rows.append({"video_id": f"v3_{split}_ext_{i:05d}", "split": split, "duration_s": t, "fps": FPS,
                         "control": f"C5_ai_{x['mode']}", "sources": pieces, "generator_ids": ["Wan21VACE_ext"],
                         "seed": seed})
    all_rows = old + rows
    write_jsonl(MANIFEST, all_rows)
    for split in ("train", "val", "test"):
        (SPLITS / f"{split}.txt").write_text("\n".join(r["video_id"] for r in all_rows if r["split"] == split) + "\n",
                                            encoding="utf-8")
    import collections
    print(f"[ext] 원본 {len(items)}개 등록, 혼합 영상 {len(rows)}개 추가:",
          dict(collections.Counter((r["split"], r["control"]) for r in rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--n", type=int, default=300)  # 검증 단계에서는 --limit 로 소량만
    ap.add_argument("--mix", type=int, default=600, help="연장 혼합 영상 수(--register)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="이번에 생성할 최대 개수(시험용)")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.cleanup:
        shutil.rmtree(MODEL_DIR, ignore_errors=True)
        print("[ext] 가중치 삭제")
    elif args.prepare:
        prepare()
    elif args.register:
        register(args.mix)
    else:
        generate(args.n, args.steps, args.limit)


if __name__ == "__main__":
    main()
