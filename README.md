# AI-TRACE

혼합 영상(실제 촬영 + AI 생성 구간)에서 **1초 단위로 AI 생성 의심 점수(0~100)**를 매기고, 웹에서 구간을 클릭하면 그 시점으로 이동해
**모델 판단에 기여한 프레임·영역**을 보여 주는 시스템. 시각지능학습 기말 프로젝트.

- 프레임 특징: CLIP ViT-B/16 (사영 전 CLS 768차원)
- 시간 모델: 2초 문맥 창(4fps × 8프레임) → Transformer 2층 → 중앙 1초 구간 점수
- 웹 데모 모델 **B5c**: 최신 생성기 16종(AIGVDBench)과 화질을 맞춘 실제 영상(OpenVid-HD 고화질 + GenBuster 일반 화질)으로 학습.
  실제 영상 화질이 정답 단서가 되지 않게 해서, 최신 시험 세트의 실제 영상 오탐을 1차 모델 33.6%에서 0.7%로 줄였다.
- 최종 판단(게이팅): B5c가 60점 이상인 구간은 B5c 점수를 그대로 쓰고, 미만인 구간은 보조 판단 모델(로지스틱 회귀, `ml/fusion.py`)이
  B5c 점수·노이즈 일관성·편집 흔적 수치 8개로 점수를 낸다. 실제 프레임에서 이어 생성한 AI(같은 장면 연장·삽입)처럼 B5c가 생김새로는
  못 잡는 구간을 보완한다. 합성 데이터 교차검증에서 같은 장면 AI 검출 15% → 70%, 실제 영상 오탐은 9.2% → 9.7%(60점 기준).
- 근거
  1. 프레임 마스킹: 창에서 프레임 하나를 빼고 다시 계산해 점수에 기여한 프레임을 찾는다.
  2. 패치 가림 히트맵(7×7): 그 프레임에서 가렸을 때 점수가 가장 많이 떨어지는 영역.
  3. 편집 흔적: 원본 fps에서 반복되는 프레임으로 다른 프레임레이트 영상을 이어 붙인 구간을 찾는다(`ml/edit_traces.py`).
  4. 노이즈 일관성: 원본 해상도에서 1초마다 노이즈 수준을 재서 영상 나머지와 2배 이상 다른 구간을 찾는다(`ml/consistency.py`).
  5. 최종 판단: 보조 판단 모델이 점수를 낸 구간은 입력 항목별 기여(가중치 × 값)를 보여 준다.

### 보고서

- **[`reports/README.md`](reports/README.md)**: 모든 실험 문서와 결과 파일 안내
- [`reports/1_baseline_report.md`](reports/1_baseline_report.md): 1차 실험 종합 (정확도·압축·근거·지름길·미학습 생성기·속도)
- [`reports/2_principles_modern.md`](reports/2_principles_modern.md): 실전 오탐 원인 분석, AI 흔적 원칙 검증, 최신 데이터 재학습(B5·B5c), 외부 탐지기 비교, 편집 흔적
- [`reports/3_final_judgment.md`](reports/3_final_judgment.md): 같은 장면 AI 삽입 실패 분석, 노이즈 일관성, 최종 판단 모델(로지스틱 회귀 게이팅), 관련 연구(TASLE) 비교
- 데이터: [`data/SOURCES.md`](data/SOURCES.md) · [`data/STATS.md`](data/STATS.md) · [`data/SHORTCUT_CHECK.md`](data/SHORTCUT_CHECK.md)

> 의심 점수는 진위를 증명하지 않습니다. 이 모델이 학습한 생성기·영상 분포 밖에서는 점수의 의미가 약합니다.

## 요구 사항

- Windows 10/11 (경로·스크립트 기준. 리눅스도 Python 부분은 동일)
- NVIDIA GPU (CUDA 12.8 지원, 8GB에서 확인), Python 3.12–3.13, [uv](https://docs.astral.sh/uv/), Node.js 20+, FFmpeg 7 이상(PATH)
- 디스크: 데이터·특징·체크포인트 합계 약 5GB

## 설치

```powershell
git clone https://github.com/sensior101/AI-Trace.git
cd AI-Trace
uv sync                       # torch는 cu128 인덱스에서 받는다
cd frontend; npm install; cd ..
uv run pytest                 # 계약·데이터·지표·API·추론 테스트
```

데이터는 기본적으로 저장소 옆 `..\ai-trace-data`에 저장된다. 바꾸려면 `$env:AITRACE_DATA="D:\경로"`.

## 데이터 만들기 (약 15분 + 다운로드)

```powershell
uv run python -m data.remote_zip index                  # GenVideo-Val.zip 목차만 읽기 (Range 요청)
uv run python -m data.remote_zip select --per-gen 32     # 생성기별 32개 (seed 20261202)
powershell -File scripts/start_downloads.ps1            # AI 영상 추출 + Kinetics-400 val part_0 (백그라운드)
uv run python -m data.extract_kinetics --n 260
uv run python -m data.normalize                         # 8fps·16:9·가운데 2/3·320×180, 실제·AI 같은 명령
uv run python -m data.build_sources --per-class 180     # CLIP 장르 + 층화 split (data/exclude.tsv 적용)
uv run python -m data.make_manifest --n 1000            # 혼합 레시피(대조군 C1~C4 포함)
uv run python -m data.validate                          # 계약·split·렌더 경계 검사 → data/STATS.md
```

## 특징 캐시 · 학습 · 평가

```powershell
uv run python -m ml.cache_features --workers 12         # 1,000개 × CRF 4종, 약 1시간 (이어받기 가능)
uv run python -m ml.train --model B0  --seeds 0 1 2
uv run python -m ml.train --model B1  --seeds 0 1 2
uv run python -m ml.train --model B3p --seeds 0 1 2
uv run python -m ml.run_experiments                     # → reports/results/RESULTS.md, results.json, figures/
uv run python -m ml.detailed_report                      # 정확도·혼동행렬·시간 → reports/results/DETAILED.md
uv run python -m ml.e4_holdout --generators Sora Gen2 ModelScope MoonValley
uv run python -m ml.failure_cases
uv run python -m ml.test_report                          # 1차 종합 보고서 → reports/1_baseline_report.md
```

최신 데이터 재학습(B5)과 원칙 검증은 [`reports/2_principles_modern.md`](reports/2_principles_modern.md)의 "재현" 절에 명령이 있다.
최종 판단 모델(합성 데이터·학습·비교)은 [`reports/3_final_judgment.md`](reports/3_final_judgment.md)의 "재현" 절에 명령이 있다. 학습된 가중치는 `models/fusion.json`(웹이 읽는다).

체크포인트: `AITRACE_DATA/checkpoints/{B0,B1,B3p,B4,B5,B5c}_seed{0,1,2}.pt` (각 수 MB).

## 웹 데모

```powershell
powershell -File scripts/start_web.ps1 -Real            # 백엔드 :8000 (실제 모델) + 프런트 :5173
# 브라우저에서 http://127.0.0.1:5173  → 영상 업로드 (MP4/MOV/WEBM, 100MB, 2초~2분)
# 기존 결과 다시 열기: http://127.0.0.1:5173/?job=<작업 ID>
```

녹화 전 점검: `uv run python -m backend.demo_check` (업로드→결과·근거 계약→이미지·Range→삭제까지 확인).
`-Real`을 빼면 스텁 예측기(가짜 점수)로 화면만 확인할 수 있다. 사용할 체크포인트는 `$env:AITRACE_MODEL="B5c_seed0"` (지정하지 않으면 B5c를 쓴다).

## 구조

```
contracts/  fixtures/   데이터·모델·웹이 맞물리는 계약(JSON Schema)과 예시, tests/test_contracts.py
data/                   수집·정규화·혼합 레시피·렌더·검사
ml/                     전처리·특징·창·모델·학습·추론·근거·실험
backend/                FastAPI (/api/v1), 단일 워커 큐, SQLite
frontend/               Vite + React + TypeScript
reports/                실험 문서, reports/results/ 는 스크립트가 만든 결과 파일
docs/                   기획서, 영역별 사양
```
