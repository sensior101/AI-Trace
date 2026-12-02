# 모듈 간 계약

데이터·모델·웹 모듈이 주고받는 형식은 여기 정의된 것뿐이다. 각 JSON Schema에 맞는 예시가 `fixtures/`에 있고,
`tests/test_contracts.py`가 둘이 서로 맞는지 검사한다.

## 1. 데이터 레이아웃 (data → ml)

`AITRACE_DATA` (기본 `C:\서현\프로젝트\ai-trace-data`)

```
raw/                         다운로드 원본. 정규화 후 삭제
sources/{source_id}.mp4      정규화 원본: 320×180(16:9 중앙 크롭), 8fps, H.264 CRF 18, 음성 없음, 최대 20초
sources.jsonl                원본 목록  → contracts/source.schema.json
manifest.jsonl               혼합 영상 레시피 → contracts/manifest.schema.json
splits/{train,val,test}.txt  video_id 목록 (manifest의 split과 일치해야 함)
features/{feat_id}/{video_id}_crf{crf}.npz   특징 캐시
```

- 원본 단위로 split을 먼저 정한다(`sources.jsonl`의 `split`). 혼합 영상은 같은 split의 원본만 쓴다.
- `data/render.py`가 다음 함수를 제공한다. 모델 쪽은 이것만 호출한다.

```python
def render_mix(entry: dict, crf: int | None, out_path: str | Path) -> Path:
    """manifest 한 줄로 영상을 만든다. crf=None이면 재압축 없이(CRF 18 기준) 연결.
    결정적이어야 한다: 같은 entry·crf → 같은 프레임."""

def frame_labels(entry: dict, times_s: Sequence[float]) -> np.ndarray:
    """각 시각의 source label (0 실제, 1 AI). 반개구간 [start_s, end_s) 기준."""
```

## 2. 추론 인터페이스 (ml → backend)

`ml/infer.py`

```python
def predict(video_path: str | Path, out_dir: str | Path,
            progress: Callable[[str, int], None] | None = None) -> dict:
    """AnalysisResult dict를 반환한다(job_id·video_url은 None; API가 채움).
    근거는 out_dir/evidence/{segment_id}.json (Evidence 스키마),
    이미지는 out_dir/assets/{asset_id}.png 로 쓴다.
    progress(stage, percent): stage ∈ decoding|inference|explaining|saving.
    GPU 사용 구간은 tools.gpu_lock.gpu_lock() 으로 감싼다.
    디코딩 불가 영상은 ValueError("UNDECODABLE: ...")."""
```

모델이 없을 때를 위해 `backend/`에 같은 시그니처의 스텁(fixtures 기반)이 있고,
환경변수 `AITRACE_PREDICTOR=stub|real`로 전환한다.

## 3. API 응답 (backend → 브라우저)

`analysis_result.schema.json`, `evidence.schema.json`, `job_status.schema.json`, `error.schema.json`.
엔드포인트 목록은 기획서 9장.

## 공통 규칙

- 시간 단위는 초, 구간은 반개구간 `[start_s, end_s)`, 1초 단위.
- 점수 색상: 0–29 low, 30–59 uncertain, 60–79 elevated, 80–100 high, null → unknown.
- `level`은 반올림된 `score`로 정한다.
