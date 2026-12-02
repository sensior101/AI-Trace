# 데이터 출처 (T1, 12/02 확인)

## AI 생성 영상 — GenVideo 검증 세트 (DeMamba)

- 저장소: ModelScope `cccnju/Gen-Video`의 `GenVideo-Val.zip` (13.93GB, 29,605개 파일). 출처 논문: DeMamba, arXiv:2405.19707. 명시적 라이선스 표기는 찾지 못했으며 연구용 공개 벤치마크로 기록한다.
- 같은 저장소의 학습용 데이터와 경량판(`cccnju/GenVideo-100K`, 230.6GB)은 디스크 예산을 넘어 쓰지 않는다.
- **통째로 받지 않는다.** 서버가 HTTP Range를 지원하므로 `data/remote_zip.py`가 zip 목차만 읽고 고른 파일만 추출한다(목차 읽기 약 2초).
- 고른 것: 10개 생성기에서 20개씩, 총 200개 (`raw/ai_select.txt`, seed 20261202). mp4·mov만 사용(GIF 제외).

| 생성기 | 검증 세트 개수 | 표본 해상도 | 표본 fps | 표본 길이 |
|---|---|---|---|---|
| Crafter | 1,398 | 1024×640 | 10 | 1.6s |
| Gen2 | 1,380 | 896×504 / 1408×768 | 24 | 4s |
| HotShot | 700 | 672×384 | 8 | 1s |
| Lavie | 1,400 | 512×320 | 24 | 2.5s |
| ModelScope | 700 | 448×256 / 1280×720 | 8 | 4s |
| MoonValley | 626 | 1184×672 | 50 | 1.8s |
| MorphStudio | 700 | 1024×576 | 8 | 2s |
| Show_1 | 700 | 576×320 | 8 | 3.6s |
| Sora | 56 | 512²~1920×1080 | 30 | 8~20s |
| WildScrape | 924 | 320×320~1920×600 | 8~30 | 2~7s |

(표본은 생성기당 3개를 ffprobe로 확인한 값)

## 실제 영상 — Kinetics-400 val (변경 사유 있음)

- **GenVideo-Val 안의 실제 영상(MSR-VTT 10,000개)은 쓰지 않는다.** 표본 6개 모두 **298×224, 3fps**로 재가공돼 있었다. AI 영상은 8~50fps, 448~1920px이므로 이대로 섞으면 모델이 생성 흔적 대신 fps·해상도로 구분하게 된다. 3fps는 우리 샘플링(4fps)보다도 낮다.
- 대신 **Kinetics-400 val**을 쓴다. GenVideo 저자들도 학습용 실제 영상으로 Kinetics-400을 썼다. 공개 S3에서 받을 수 있고(`https://s3.amazonaws.com/kinetics/400/val/part_0.tar.gz`, 1.44GB), 원본 fps가 유지된 약 10초 클립이다.
- part_0에서 260개(여유분 포함)를 꺼낸 뒤 tar를 지운다(`data/extract_kinetics.py`). 라이선스: 영상은 YouTube 원저작물(연구 목적 사용), 주석은 CC BY 4.0.

## 정규화 (`data/normalize.py`)

- 실제·AI 모두 같은 명령: `fps=8 → 320×180이 되도록 비율 유지 확대/축소 → 중앙 크롭 → H.264 CRF 18, yuv420p, 음성 제거, 최대 20초`.
- 8fps·320×180으로 **낮춰서** 맞춘다. 대부분의 생성기가 8fps라 프레임 복제가 생기지 않는다. 원본 fps·해상도는 `native_fps`, `native_size`로 남긴다.
- 남는 위험: 콘텐츠 차이(Kinetics는 사람 행동 위주, AI는 프롬프트 장면), 원본 해상도 차이에서 오는 선명도 차이. → `data/SHORTCUT_CHECK.md`(T13)와 대조군 C1~C4로 점검한다.
