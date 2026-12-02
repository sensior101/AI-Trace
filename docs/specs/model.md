# 상세 사양 — 모델·실험·XAI

기획서 7·11·12장과 `contracts/`를 함께 본다. GPU 코드는 전부 `tools.gpu_lock.gpu_lock()` 안에서 실행한다.

GPU: RTX 5060 Ti 8GB 1장을 웹 데모와 나눠 쓴다. GPU 코드는 전부 `tools.gpu_lock.gpu_lock()` 안에서 실행한다.
데이터(`AITRACE_DATA`)는 데이터 파이프라인(`data/`)이 만든다. 준비 전에는 합성 영상으로 개발한다.

## 단계 1 — 기반 (G1, 12/03까지)

- 환경 확인: `uv run python -c "import torch; print(torch.cuda.is_available())"`가 True여야 한다. 아니면 CUDA 설치부터 확인한다.
- `ml/preprocess.py`: PyAV로 PTS 기준 4fps 샘플링(정규화 영상은 8fps이므로 2프레임마다 1장), 224×224, CLIP 정규화. **학습과 추론이 같은 함수를 쓴다.** 디코딩 실패 프레임은 시각과 함께 누락으로 표시.
- `ml/features.py`: `openai/clip-vit-base-patch16` 비전 인코더(fp16)로 프레임 특징 추출. 사영 후 512차원과 사영 전 768차원 중 하나를 고르고
  근거를 남긴다(UnivFD는 사영 전 특징 사용). 캐시: `features/{feat_id}/{video_id}_crf{crf}.npz` (times float32, feats float16, valid bool).
  `ml/cache_features.py`: manifest의 각 영상을 `data.render.render_mix`로 원본(crf=None)과 CRF 18/23/28/35로 렌더 → 추출 → 렌더 파일 삭제.
  이어서 할 수 있게 만든다(이미 있는 캐시는 건너뛰기). 처리 속도와 예상 총 시간을 로그에 남긴다.
- `ml/windows.py`: 1초 구간마다 2초 문맥 창(최대 8프레임) + padding mask, soft target = 구간 내 AI 프레임 비율(`data.render.frame_labels`).
- `ml/metrics.py` + `tests/test_ml_metrics.py`: Segment F1·AUROC(정답 = AI 비율 ≥ 0.5), 영상별 Temporal IoU, 경계 MAE(+미매칭 수), ECE. 손으로 계산한 작은 예제로 단위 테스트.

## 단계 2 — 학습과 추론 (G2, 12/04까지)

- 모델: B0(선형 헤드, 프레임 점수 평균), B1(Temporal Transformer 2층·4 heads·hidden 256), B3′(B1 + 학습 중 CRF 버전 무작위 선택).
  손실 BCEWithLogits(soft target, padding 제외), AdamW, early stopping(val Segment F1). **seed 3개.** `configs/*.yaml`로 설정 관리.
- 보정: val에서 temperature T 적합, 보정 전후 ECE.
- `ml/infer.py`의 `predict()` — 계약 그대로. 출력은 반드시 `tests.test_contracts.validate_analysis_result`를 통과해야 하고(`tests/test_ml_infer.py`),
  근거 파일은 `validate_evidence`를 통과해야 한다. 60초 영상 처리 시간과 최대 VRAM을 측정해 기록한다.
- `ml/explain.py`: **프레임 마스킹**(문맥 창에서 프레임 하나를 padding mask로 빼고 재추론, delta = 원본 − 마스킹 후). 점수 ≥ 60 구간만 계산하고 나머지는 `not_computed`.
  여유가 있으면 패치 가림(상위 1~2프레임, 7×7 격자, CLIP부터 재계산) 히트맵 PNG.

## 단계 3 — 실험 (G3, 12/05까지)

`ml/run_experiments.py` 하나로 전부 재현되게 하고, 결과는 `reports/`에 JSON + Markdown 표 + 그림으로 **스크립트가 직접** 쓴다.
- E1 B0 vs B1, E3 B1 vs B3′의 CRF별 성능, E5 상위 기여 프레임/패치 제거 vs 무작위 제거의 점수 하락(R3 faithfulness).
- 대조군 C1~C4: 대조군별 점수 분포, **실제+실제 연결 경계 ±1초의 점수**(장면 전환 지름길 여부). 결과가 나빠도 그대로 보고.
- 실패 사례 3건 이상: 증상 → 재현 조건 → 원인 가설 → 수정 → 재검증. 프레임 이미지 포함.
- 여유 시: B2/B3(LoRA rank 8, alpha 16, Q/V, dropout 0.05), E4(미학습 생성 모델).

## 지켜야 할 것

- 테스트 세트로 임계값·하이퍼파라미터를 고르지 않는다.
- 체크포인트는 실험별 최고 1개만 `AITRACE_DATA/checkpoints/`에 남긴다.
