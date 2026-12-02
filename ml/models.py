"""비교 모델. 입력은 모두 캐시된 CLIP 특징(768)이다.

B0  FrameLinear      : 프레임마다 선형 점수 → 구간 안 프레임 확률 평균 (프레임 독립 기준선)
B1  TemporalTransformer : 2초 창(8프레임) → Transformer 2층 → 구간 안 토큰 평균 → logit
B3′ = B1 + 학습 중 CRF 무작위 선택(압축 증강). 구조는 B1과 같다.
B1r / B3r = B1 / B3′의 정규화 강화판(hidden 128, dropout 0.3, 입력 dropout 0.2 + 학습 중 프레임 25% 무작위 가림).
  B1이 학습 손실은 거의 0인데 검증 F1이 정체하는(원본 약 250개에 과적합) 문제에 대한 대응. 검증 세트로만 판단한다.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ml.features import FEAT_DIM
from ml.windows import WIN


class FrameLinear(nn.Module):
    kind = "frame"

    def __init__(self, dim: int = FEAT_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def frame_logits(self, x: torch.Tensor) -> torch.Tensor:  # [..., D] → [...]
        return self.head(self.norm(x)).squeeze(-1)

    def segment_prob(self, x: torch.Tensor, mask: torch.Tensor, in_seg: torch.Tensor) -> torch.Tensor:
        """x [B,W,D], mask/in_seg [B,W] → 구간 확률 [B] (구간 안 유효 프레임이 없으면 창 전체 평균, 그것도 없으면 nan)."""
        p = torch.sigmoid(self.frame_logits(x))
        use = in_seg & mask
        use = torch.where(use.any(1, keepdim=True), use, mask)
        n = use.sum(1)
        out = (p * use).sum(1) / n.clamp(min=1)
        return torch.where(n > 0, out, torch.full_like(out, float("nan")))


class TemporalTransformer(nn.Module):
    kind = "window"

    def __init__(self, dim: int = FEAT_DIM, hidden: int = 256, layers: int = 2, heads: int = 4, dropout: float = 0.1,
                 in_dropout: float = 0.0):
        super().__init__()
        self.in_drop = nn.Dropout(in_dropout)  # 파라미터가 없어 기존 체크포인트 키(inp.0, inp.1)와 호환된다
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.pos = nn.Parameter(torch.zeros(1, WIN, hidden))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def logits(self, x: torch.Tensor, mask: torch.Tensor, in_seg: torch.Tensor) -> torch.Tensor:
        """x [B,W,D], mask [B,W](True=유효), in_seg [B,W] → [B]. 모든 프레임이 가려진 창은 nan."""
        empty = ~mask.any(1)
        safe_mask = mask.clone()
        safe_mask[empty, 0] = True  # 전부 가려지면 attention이 nan이 되므로 하나만 열어 둔다
        h = self.encoder(self.inp(self.in_drop(x)) + self.pos, src_key_padding_mask=~safe_mask)
        use = in_seg & mask
        use = torch.where(use.any(1, keepdim=True), use, safe_mask)
        pooled = (h * use.unsqueeze(-1)).sum(1) / use.sum(1, keepdim=True).clamp(min=1)
        z = self.out(pooled).squeeze(-1)
        return torch.where(empty, torch.full_like(z, float("nan")), z)


def build(name: str) -> nn.Module:
    if name == "B0":
        return FrameLinear()
    if name in ("B1r", "B3r"):
        return TemporalTransformer(hidden=128, dropout=0.3, in_dropout=0.2)
    return TemporalTransformer()
