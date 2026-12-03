# 실험 보고서

## 문서 (순서대로 읽기)

| 문서 | 내용 |
|---|---|
| [1_baseline_report.md](1_baseline_report.md) | 1차 실험 종합: B0·B1·B3′ 정확도, 압축 강건성, 근거 충실성, 지름길 검사, 미학습 생성기, 속도 |
| [1_baseline_failures.md](1_baseline_failures.md) | 1차 실패 사례 4건 (증상 → 재현 → 원인 → 수정 → 재검증) |
| [2_principles_modern.md](2_principles_modern.md) | 2·3차 실험: 실전 오탐 원인, AI 흔적 원칙 검증, 최신 데이터 재학습(B4·B5·B5c), 외부 탐지기 CakeLens 비교, 편집 흔적 근거 |
| [3_final_judgment.md](3_final_judgment.md) | 4차 실험: 같은 장면 AI 삽입 실패 원인, 노이즈 일관성 근거, 최종 판단 모델(스태킹 vs 게이팅, 로지스틱 회귀 적극성 비교), 관련 연구(TASLE) 비교 |

## 핵심 결과

| 모델 | 학습 데이터 | 1차 테스트 정확도 | 최신 시험 AUROC | 최신 시험 실제 오탐 (80점) |
|---|---|---|---|---|
| B3′ | 옛 생성기 10종 + Kinetics | 94.4% | 0.736 | 33.6% |
| B4 | B3′ + Wan 2.1 + DAVIS·휴대폰 | 93.3% | 0.803 | 12.1% |
| B5 | 최신 생성기 16종 + 화질 정렬 실제 | – | 0.873 | 0.7% |
| **B5c (웹 데모의 모델 A)** | B5에서 시험 사례와 같은 장면 제외 | – | **0.874** | **0.7%** |
| CakeLens v5 (외부) | 공개 가중치 | – | 0.657 | 16.4% |

1차 테스트는 옛 생성기 데이터, 최신 시험은 AIGVDBench 16종(AI 163개)과 OpenVid-HD·GenBuster 실제(140개)로 했다. B5·B5c는 옛 생성기 데이터로 학습하지 않아 1차 테스트로 평가하지 않았다.

웹 데모의 최종 점수는 게이팅이다: B5c ≥ 60이면 B5c 점수, 미만이면 보조 판단 모델(로지스틱 회귀) 점수. 합성 혼합 영상 713개(원본 단위 교차검증, 60점 기준)에서 같은 장면 AI 삽입 검출 15.2% → 69.7%, 다른 장면 AI 삽입 63.9% → 82.2%, AI 단독 71.8% → 72.2%, 실제 원본 오탐 9.2% → 9.7%([3_final_judgment.md](3_final_judgment.md)).

## 결과 파일 (`results/`)

모두 스크립트가 직접 쓴 파일이다. 손으로 고치지 않는다.

| 파일 | 만드는 스크립트 |
|---|---|
| `RESULTS.md`, `results.json`, `figures/` | `ml/run_experiments.py` |
| `DETAILED.md`, `detailed.json`, `inference_perf.json` | `ml/detailed_report.py` |
| `E4.md`, `e4_holdout.json` | `ml/e4_holdout.py` |
| `e2_*.json` | `ml/lora.py` |
| `failures/` | `ml/failure_cases.py` |
| `figures/slides/` | `ml/figures.py` (발표용 그림) |
| `train/` | `ml/train.py` (모델·seed별 학습 기록) |
| `round2_compare.json` | `ml/round2.py` (B3′ vs B4) |
| `principles_table.md`, `principles2_table.md`, `principles3_table.md` | `ml/principles.py`, `ml/principles2.py` |
| `modern_compare.json` | `ml/compare_modern.py` (최신 시험 세트 비교, CakeLens는 `tools/cakelens_eval.py`) |
| `measure_fp.json` | `ml/measure_check.py` (노이즈 일관성·편집 흔적의 실제 영상 오탐, 실전 사례) |
| `fusion.json` | `ml/fusion.py train` (스태킹 판단 모델 비교) |
| `fusion_gate.json` | `ml/fusion.py train_gate` (게이팅 판단 모델, 적극성 w 비교, 실전 사례) |
