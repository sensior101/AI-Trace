# 상세 사양 — 데이터

데이터 저장 위치는 환경변수 `AITRACE_DATA`(기본값은 저장소 옆 `ai-trace-data` 폴더). 계약은 `contracts/`.

**출처(12/02 확정):** AI = GenVideo(DeMamba) 검증 세트의 10개 생성기에서 20개씩(`data/remote_zip.py`로 zip에서 필요한 것만 추출). 실제 = **Kinetics-400 val**(part_0). GenVideo-Val에 든 실제 영상(MSR-VTT)은 **3fps·298×224로 재가공돼 있어** fps·해상도만으로 구분되므로 쓰지 않는다. 자세한 근거는 `data/SOURCES.md`.

fps·해상도 지름길 대책: 대부분의 생성기가 8fps라서 **모든 영상을 8fps·320×180으로 낮춰** 맞춘다(올리지 않고 낮추므로 프레임 복제가 없다). `native_fps`·`native_size`는 기록하고, `data/SHORTCUT_CHECK.md`에 생성기별 분포를 적는다. AI 클립은 대부분 1~4초로 짧다.

목표: 한 영상 안에서 AI 생성 구간의 시간 위치를 맞히는 모델을 학습할 **혼합 영상 데이터셋**. 가장 중요한 품질 기준은
**모델이 생성 흔적 대신 출처 차이(해상도·비율·fps·코덱·장르·장면 전환)를 배우지 못하게 하는 것**이다.

## 단계 1 — 파이프라인 (G1, 12/03까지)

- `data/normalize.py`: raw → `sources/{source_id}.mp4`. 16:9 중앙 크롭 → 가운데 2/3(워터마크 제거) → 320×180, 8fps, H.264 CRF 18, yuv420p, 음성 제거, 최대 20초.
  **AI와 실제를 똑같은 명령으로** 처리한다. 원본 fps·크기는 `native_fps`, `native_size`로 기록한다. 정규화가 끝나면 raw를 지운다.
- `data/build_sources.py`: `sources.jsonl` 작성 + **원본 단위 split** 70/15/15. 장르와 생성 모델이 split마다 고르게 나뉘도록 층화한다.
  E4용으로 생성 모델 하나를 test에만 두는 옵션(`--holdout-generator`)을 만든다.
- `data/make_manifest.py`: 혼합 레시피 `manifest.jsonl` 생성(seed 고정). 구성 비율 제안(장르는 CLIP zero-shot으로 실제·AI에 똑같이 붙인다):
  일반 혼합 60% / C3 무편집 실제 10%, 무편집 AI 10% / C1 실제+실제 10% / C2 AI+AI 10%. 일반 혼합 중 같은 장르로만 만든 것은 `C4_genre_matched`.
  길이 10~60초. AI 조각은 클립 길이 그대로(대부분 1~4초, 최대 10초), **실제 조각 길이는 AI 클립 길이 분포에서 뽑아** 컷 빈도가 단서가 되지 않게 한다. AI 구간은 AI 클립 1~3개를 이어 만든다. 같은 split의 원본만 쓴다. **AI 구간 위치가 영상 앞부분에 치우치지 않게** 한다.
- `data/render.py`: 계약의 `render_mix(entry, crf, out_path)`, `frame_labels(entry, times_s)`. 결정적이어야 한다.
  혼합 영상은 저장하지 않는다(레시피만). 특징 추출 단계에서 필요할 때 렌더하고 지운다.
- `data/validate.py` + `tests/test_data_*.py`: 모든 줄이 스키마를 통과, `tests/test_contracts.validate_manifest_entry` 통과,
  split 간 source_id 교집합 0, 레이블 시각 정확성(렌더한 영상의 프레임 수·길이 검사), 클래스·장르·split 분포 표를 `data/STATS.md`에 출력.
- 규모: 원본 **실제 180 / AI 180**(12/02 확정, 제외 목록 적용 후), 혼합 1,000개 목표(최소 600).

## 단계 2 — 지원 (G2~G3)

- 지름길 점검: 실제/AI 원본의 평균 밝기·채도·움직임 크기(프레임 차분)·인코딩 비트레이트 분포를 비교해 `data/SHORTCUT_CHECK.md`에 적는다. 차이가 크면 결과 해석에 반영한다.
- 발표용 데이터 구축 그림 1장(`data/figures/`)과 데이터셋 설명 문단.

## 지켜야 할 것

- 라이선스가 불분명한 영상은 쓰지 않는다. 모든 원본에 출처·라이선스를 기록한다(GenVideo는 "연구 목적 공개 벤치마크, DeMamba 논문"으로 기록).
- raw는 정규화 즉시 삭제하고 `tools/disk_check.py`를 자주 실행한다.
