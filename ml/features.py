"""CLIP ViT-B/16 비전 인코더로 프레임 특징을 뽑는다.

특징 선택: 사영(projection) 전 CLS 토큰(post-layernorm, 768차원) = vision_model의 pooler_output.
UnivFD(Ojha et al., CVPR 2023)처럼 사영 전 표현이 저수준 흔적을 더 많이 남긴다는 근거로 고른다.
"""
from __future__ import annotations

import numpy as np

MODEL_NAME = "openai/clip-vit-base-patch16"
FEAT_ID = "clipb16_cls768"
FEAT_DIM = 768


class FrameEncoder:
    def __init__(self, device: str | None = None, dtype=None):
        import torch
        from transformers import CLIPVisionModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.model = CLIPVisionModel.from_pretrained(MODEL_NAME, torch_dtype=self.dtype).to(self.device).eval()

    def encode(self, x, batch_size: int = 32) -> np.ndarray:
        """x: torch [N,3,224,224] (CLIP 정규화됨) → np.float16 [N,768]."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(x), batch_size):
                xb = x[i:i + batch_size].to(self.device, dtype=self.dtype, non_blocking=True)
                out.append(self.model(pixel_values=xb).pooler_output.float().cpu().numpy())
        return np.concatenate(out).astype(np.float16) if out else np.zeros((0, FEAT_DIM), np.float16)
