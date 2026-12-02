"""최신 공개 생성 모델(Wan 2.1 T2V 1.3B)로 AI 영상을 직접 만든다 → AITRACE_DATA/raw/modern/wan21/

기존 AI 원본은 2023~2024년 초 생성기 위주라, 2025년 공개 모델로 만든 영상을 추가한다.
프롬프트는 실제 영상(Kinetics: 사람의 일상 동작 위주)과 장르 비율을 맞춰, 내용 차이가 지름길이 되지 않게 한다.

디스크 절약: 공식 가중치는 fp32라 29GB다. 파일을 하나씩 받아 bf16으로 바꿔 저장하고 원본은 바로 지운다(약 15GB).
다 만들면 `--cleanup`으로 가중치를 지운다.

    uv run python -m data.gen_wan --prepare          # 가중치 준비(한 번)
    uv run python -m data.gen_wan --n 160            # 생성(이어서 가능)
    uv run python -m data.gen_wan --cleanup          # 가중치 삭제
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from data.common import DATA, LOGS

REPO_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
MODEL_DIR = DATA / "models" / "wan21_t2v_1.3b_bf16"
OUT = DATA / "raw" / "modern" / "wan21"
PROMPTS = OUT / "prompts.jsonl"

PEOPLE = [
    "a man jogging along a park path", "a woman chopping vegetables in a home kitchen", "a teenager shooting a basketball on an outdoor court",
    "a person playing acoustic guitar on a sofa", "a man doing push-ups on a gym floor", "a woman doing yoga on a mat by a window",
    "two kids riding bicycles on a suburban street", "a man shoveling snow in front of a house", "a woman walking a dog on a sidewalk",
    "a person typing on a laptop at a cafe table", "a chef flipping food in a frying pan", "a man fixing a bicycle tire in a garage",
    "a girl jumping rope in a backyard", "a woman watering plants on a balcony", "a man swimming laps in an indoor pool",
    "a person skateboarding down a ramp at a skate park", "two people dancing in a living room", "a man mowing a lawn",
    "a woman brushing her hair in front of a mirror", "a boy kicking a soccer ball in a field", "a barista pouring latte art",
    "a person climbing an indoor bouldering wall", "an old man reading a newspaper on a bench", "a woman lifting dumbbells in a gym",
    "a man washing dishes at a sink", "a person painting a wall with a roller", "a drummer playing a drum kit in a small room",
    "a woman knitting on a couch", "a man throwing darts at a bar", "kids playing tag in a playground",
]
ANIMAL = [
    "a dog running across a grassy yard", "a cat stretching on a windowsill", "a horse trotting in a paddock",
    "ducks swimming in a pond", "a parrot sitting on a perch", "a puppy chewing a toy on a carpet",
]
OBJECT = [
    "hands kneading bread dough on a wooden table", "a pot of soup boiling on a stove", "close-up of hands assembling a lego model",
    "a car driving down a city street", "a coffee machine pouring espresso", "hands folding laundry on a bed",
]
STYLE = ["handheld phone camera", "static camera", "slow pan", "medium shot", "close-up shot", "wide shot"]
LIGHT = ["daylight", "indoor lighting", "evening light", "overcast day"]
NEG = ("cartoon, anime, illustration, painting, text, watermark, logo, subtitles, blurry, low quality, "
       "deformed, extra limbs, static frame")


def build_prompts(n: int, seed: int = 20261203) -> list[dict]:
    rng = random.Random(seed)
    # 실제 원본 장르 비율에 맞춤: 사람 ~55%, 사물 ~25%, 동물 ~20%
    pools = [("people", PEOPLE, 0.55), ("object", OBJECT, 0.25), ("animal", ANIMAL, 0.20)]
    out = []
    for i in range(n):
        r, acc = rng.random(), 0.0
        for genre, pool, frac in pools:
            acc += frac
            if r <= acc:
                break
        subject = rng.choice(pool)
        text = f"{subject}, {rng.choice(STYLE)}, {rng.choice(LIGHT)}, realistic video, natural motion"
        out.append({"id": f"wan21_{i:04d}", "prompt": text, "genre": genre, "seed": rng.randrange(1 << 31)})
    return out


def prepare():
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
    import torch
    from safetensors.torch import load_file, save_file

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(REPO_ID)
    small = [f for f in files if not f.endswith(".safetensors")]
    snapshot_download(REPO_ID, allow_patterns=small, local_dir=MODEL_DIR)
    tmp = DATA / "models" / "_tmp_dl"
    for f in sorted(x for x in files if x.endswith(".safetensors")):
        dst = MODEL_DIR / f
        if dst.exists():
            continue
        t0 = time.time()
        p = hf_hub_download(REPO_ID, f, local_dir=tmp)
        sd = load_file(p)
        keep_fp32 = f.startswith("vae/")  # VAE는 fp32 권장(작음)
        sd = {k: (v if keep_fp32 or not v.is_floating_point() else v.to(torch.bfloat16)) for k, v in sd.items()}
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(dst), metadata={"format": "pt"})
        del sd
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[wan] {f} → bf16 ({dst.stat().st_size / 1e9:.2f}GB, {time.time() - t0:.0f}s)", flush=True)
    print(f"[wan] 준비 완료: {sum(p.stat().st_size for p in MODEL_DIR.rglob('*') if p.is_file()) / 1e9:.1f}GB")


def generate(n: int, frames: int, steps: int, height: int = 480, width: int = 832):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline
    from diffusers.utils import export_to_video
    from tools.gpu_lock import gpu_lock

    OUT.mkdir(parents=True, exist_ok=True)
    prompts = build_prompts(n)
    PROMPTS.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8")
    todo = [p for p in prompts if not (OUT / f"{p['id']}.mp4").exists()]
    print(f"[wan] 생성 {len(todo)}개 남음 (전체 {n}), {frames}프레임·{steps}스텝", flush=True)
    if not todo:
        return
    with gpu_lock("data:gen_wan"):
        vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(MODEL_DIR, vae=vae, torch_dtype=torch.bfloat16)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)  # 480p 권장값
        # 텍스트 인코더(11GB)는 8GB GPU에 한 번에 안 들어간다. CPU 계산은 너무 느리므로(bf16),
        # 층 단위로 GPU에 올렸다 내리는 방식(sequential offload)으로 프롬프트를 8개씩 묶어 한 번에 임베딩한다.
        from accelerate import cpu_offload
        cpu_offload(pipe.text_encoder, execution_device=torch.device("cuda"))
        t0 = time.time()
        embs = {}
        with torch.no_grad():
            _, neg = pipe.encode_prompt(prompt="x", negative_prompt=NEG, do_classifier_free_guidance=True,
                                        device=torch.device("cuda"), dtype=torch.bfloat16)
            neg = neg.cpu()
            for i in range(0, len(todo), 8):
                chunk = todo[i:i + 8]
                pe, _ = pipe.encode_prompt(prompt=[p["prompt"] for p in chunk], do_classifier_free_guidance=False,
                                           device=torch.device("cuda"), dtype=torch.bfloat16)
                for p, e in zip(chunk, pe.cpu()):
                    embs[p["id"]] = e[None]
        print(f"[wan] 프롬프트 임베딩 {len(todo)}개 {time.time() - t0:.0f}s", flush=True)
        pipe.text_encoder = None
        import gc
        gc.collect()
        pipe.to("cuda")
        pipe.vae.enable_tiling()  # 디코딩 메모리 절약(8GB에서 공유 메모리로 넘치지 않게)
        t_all = time.time()
        for k, p in enumerate(todo, 1):
            t0 = time.time()
            g = torch.Generator("cpu").manual_seed(p["seed"])
            frames_out = pipe(prompt_embeds=embs[p["id"]].to("cuda"), negative_prompt_embeds=neg.to("cuda"),
                              height=height, width=width, num_frames=frames, num_inference_steps=steps,
                              guidance_scale=5.0, generator=g).frames[0]
            tmp = OUT / f"{p['id']}.tmp.mp4"
            export_to_video(frames_out, str(tmp), fps=16)
            tmp.replace(OUT / f"{p['id']}.mp4")
            el = time.time() - t_all
            print(f"[wan] {k}/{len(todo)} {p['id']} {time.time() - t0:.0f}s · 남은 시간 약 {el / k * (len(todo) - k) / 60:.0f}분",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--frames", type=int, default=33, help="16fps 기준 33프레임 ≈ 2초 (8GB에서 VRAM 안에 들어가는 길이)")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.cleanup:
        shutil.rmtree(MODEL_DIR, ignore_errors=True)
        print("[wan] 가중치 삭제")
        return
    if args.prepare:
        prepare()
        return
    generate(args.n, args.frames, args.steps, args.height, args.width)


if __name__ == "__main__":
    main()
