# 상세 사양 — 웹/API

기획서 4·5·9·10·11장과 `contracts/`를 함께 본다. 모델(`ml/infer.py`)이 준비되기 전에는 fixtures 기반 스텁으로 끝까지 완성하고, 준비되면 환경변수로 전환한다.

## 백엔드 (FastAPI, `backend/`)

- `uv run uvicorn backend.app:app --port 8000`. Base `/api/v1`. 엔드포인트와 상태 코드는 기획서 9장, 응답 형식은 계약 스키마.
- 업로드 검증: 확장자와 실제 컨테이너(PyAV로 열어 확인) MP4/MOV/WEBM, ≤100MB(스트리밍으로 세면서 초과 시 중단), 길이 2~120초.
  파일명은 쓰지 않고 `AITRACE_DATA/jobs/{uuid}/input.{ext}`로 저장.
- 작업 큐: 프로세스 안 단일 워커 스레드, SQLite(`AITRACE_DATA/jobs.db`)에 상태 저장. 서버 재시작 시 running 작업은 failed로 정리.
- 예측기: `AITRACE_PREDICTOR=stub`(기본)이면 `backend/stub_predictor.py`가 fixtures를 영상 길이에 맞게 늘리거나 잘라 계약을 지키는 결과를 만든다.
  단계별 진행률도 흉내 낸다. `real`이면 `from ml.infer import predict`. 시그니처는 `contracts/README.md` 2절.
  API는 결과의 `job_id`, `video_url`을 채운다.
- 영상은 Range 요청(206)을 지원한다. asset은 결과 폴더에 실제로 있는 ID만 허용한다(경로 조작 차단).
- 오류는 `error.schema.json` 형식으로 하고, 내부 경로나 스택트레이스를 노출하지 않는다.
- 테스트 `backend/tests/`: 모든 응답을 `tests.test_contracts`의 검증 함수와 스키마로 검사. 정상 흐름, 415/413/422/404/409, Range, 경로 조작 시도.
- 삭제(DELETE)는 P2이므로 다른 것을 다 끝낸 뒤에 만든다.

## 프런트엔드 (Vite + React + TypeScript, `frontend/`)

- 개발 서버의 `/api`를 8000으로 프록시. 상단(제목·업로드·상태), 중앙 플레이어, 그 아래 **타임라인**, 오른쪽 또는 아래 **근거 패널**, 하단 한계 안내와 JSON 내보내기.
- 타임라인: 1초 칸을 색으로 칠함(low 초록 / uncertain 노랑 / elevated 주황 / high 빨강 / unknown 회색). 그 위에 점수 꺾은선과 80 기준선,
  재생 위치 표시. 칸 클릭 → 해당 시작 시점으로 seek, 선택 상태 유지, 근거 조회. 키보드(←/→, Enter)로도 이동 가능.
  **색만으로 정보를 전달하지 않는다**: 선택 칸과 hover 칸에 점수 숫자·등급 텍스트를 표시.
- 근거 패널: 구간 시간·점수·등급, 기여 프레임 썸네일과 delta_score 막대, 히트맵 오버레이 토글(heatmap_asset_id가 있을 때),
  summary, limitations. `unavailable` / `not_computed`일 때 "근거 없음" 문구를 명확히.
- 진행 상태: 1초 polling, 단계 이름과 진행률. failed면 오류 메시지와 재업로드 버튼.
- 화면 하단 상시 문구: "의심 점수는 진위를 증명하지 않으며, 낮은 점수가 실제 촬영을 보장하지 않습니다."
- 발표 데모용이므로 깔끔하고 읽기 쉬운 디자인. 1280×720 녹화 화면에서 잘 보이게.

## 순서와 게이트

1. G1(12/03): 스텁 모드에서 업로드 → 진행률 → 타임라인 → 클릭 → 근거 → 내보내기가 브라우저에서 동작. 백엔드 테스트 통과.
2. G2(12/04): `ml/infer.py`가 준비되면 `AITRACE_PREDICTOR=real`로 실제 영상 검증. 계약 불일치는 `contracts/`·`fixtures/`·테스트를 함께 고쳐 맞춘다.
3. G3 이후: 데모 시나리오 리허설용 스크립트(`backend/demo_check.py`: 샘플 영상 업로드 → 결과 검사), README의 실행 방법 절.
