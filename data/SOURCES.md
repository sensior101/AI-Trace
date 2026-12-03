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

- 실제·AI 모두 같은 명령: `fps=8 → 16:9 중앙 크롭 → 가운데 2/3 크롭 → 320×180으로 축소 → H.264 CRF 18, yuv420p, 음성 제거, 최대 20초` (가운데 2/3 크롭의 이유는 아래 워터마크 절).
- 8fps·320×180으로 **낮춰서** 맞춘다. 대부분의 생성기가 8fps라 프레임 복제가 생기지 않는다. 원본 fps·해상도는 `native_fps`, `native_size`로 남긴다.
- 남는 위험: 콘텐츠 차이(Kinetics는 사람 행동 위주, AI는 프롬프트 장면), 원본 해상도 차이에서 오는 선명도 차이. → `data/SHORTCUT_CHECK.md`(T13)와 대조군 C1~C4로 점검한다.

## 워터마크·화면 글자 대책 (12/02 전수 검사)

- 첫 정규화 결과를 생성기별로 확인해 보니 AI 영상 상당수에 **구석 워터마크**가 있었다: `PIKA LABS`(Gen2·ModelScope·MorphStudio·Show_1 폴더 일부), `moonvalley.ai`(MoonValley), 색 로고(WildScrape). 그대로 두면 모델이 로고를 학습한다.
- 대책: 모든 영상(실제 포함)을 16:9 크롭 뒤 **가운데 2/3만** 쓴다(`ZOOM=1.5`). 이 때문에 크롭 영역 가로가 320px 미만인 원본은 확대가 필요하므로 실제·AI 구분 없이 제외한다(81개 제외).
- 정규화 후 **AI 295개, 실제 203개의 프레임을 모두 눈으로 확인**했다. 구석 워터마크는 남지 않았다.
- 같은 기준으로 `data/exclude.tsv`에 28개를 뺐다: AI 합성/분할 화면 6개, 실제 영상의 화면 위 글자(스톡 워터마크·방송 그래픽·자막·URL) 17개, 검은 띠(cropdetect, 실제 3·AI 3).
- AI 장면 안의 글자(간판·표지판)와 실제 장면 안의 글자(칠판·현수막)는 콘텐츠이므로 남겼다.

## 최종 (sources.jsonl)

- 클래스당 180개, 총 360개. AI는 생성기 10종에서 고르게(WildScrape만 17개 중 일부). 원본 단위 층화 split:
  train 실제 126 / AI 122, val 27 / 29, test 27 / 29.
- CLIP zero-shot 장르 분포: 실제는 people 95·object 45·animal 33, AI는 people 56·animal 52·object 41·city 19. **실제에는 landscape·city가 거의 없다** → C4(같은 장르끼리 혼합) 대조군과 장르별 성능으로 점검한다.

## 2차 추가 (12/03): Wan 2.1 직접 생성 · DAVIS · 휴대폰

- AI: Wan 2.1 T2V 1.3B로 직접 생성한 80개 (`data/gen_wan.py`, 모델 Apache-2.0). 실제: DAVIS 2017 480p, 직접 촬영한 휴대폰 영상(학습 전용, 저장소에 넣지 않음).
- 추가 방법: `data/extend_sources.py`, `data/extend_manifest.py` (혼합 영상 id는 `v2_`로 시작). 이 데이터로 학습한 모델이 B4다.

## 3차 (12/03): 최신 생성기와 화질을 맞춘 실제 영상

옛 생성기(GenVideo, 2023~24년 초)는 거의 정지 화면이라 "변화가 적으면 AI" 같은 지름길을 만든다. 저화질 실제 영상(Kinetics)만 쓰면 "깨끗하면 AI" 지름길이 생긴다. 그래서 B5는 아래 데이터만으로 학습했다(`data/modern_fetch.py`로 HTTP Range를 써서 필요한 영상만 추출).

| 출처 | 내용 | 개수 | 라이선스 |
|---|---|---|---|
| [AIGVDBench](https://huggingface.co/datasets/AIGVDBench/AIGVDBench) ClosedSource | Kling, Gen-3, Luma, Sora, Jimeng, Vidu, Wan API(각 40), Pika(25) | 305 | CC-BY-4.0 |
| AIGVDBench OpenSource | HunyuanVideo 30, LTX T2V 25·I2V 20, CogVideoX 1.5 30, EasyAnimate T2V 25·I2V 20, Pyramid-Flow 25, Wan 2.1 30 | 205 | CC-BY-4.0 |
| AIGVDBench Real | OpenVid-HD 고화질 실제 | 450 | CC-BY-4.0 |
| [GenBuster-200K-mini](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini) train/real | 일반 화질 실제 | 250 | MIT |

- 실제 영상에 고화질(OpenVid-HD)과 일반 화질(GenBuster)을 섞어, 화질이 정답 단서가 되지 않게 했다(Real Data Lies, ICML 2026의 품질 정렬).
- 정규화는 1차와 같은 명령(`data/normalize.py`). 1,210개 모두 통과했다.
- split(`data/modern_sources.py`): 원칙 3차 측정에 쓴 영상 중 실제 전부와 AI 생성기당 10개를 test로 고정했다. 나머지는 train 85%, val 15%. 원본 수는 train 실제 504 / AI 343, val 84 / 68, test 141 / 179. 혼합 영상 1,200개(id `v3_`)를 만들었다.

## 4차 (12/04): 같은 장면 AI 삽입과 최종 판단 모델 데이터

- **같은 장면 AI 클립 15개:** Wan 2.1 VACE 1.3B(Apache-2.0)로 직접 생성했다(`data/gen_extend.py`). 실제 영상(OpenVid-HD·GenBuster의 train·val split)의 일부 프레임을 조건으로 주고 앞·뒤·가운데를 생성해, 실제 촬영본에서 이어지는 AI 구간을 만든다(연장·앞 삽입·중간 삽입 각 5개). 480×272, 16fps.
- **판단 모델 학습용 합성 영상 713개:** 새 다운로드 없이 기존 파일을 ffmpeg로 이어 붙였다(`data/fusion_data.py`). B5c가 학습 때 보지 않은 val·test split만 썼다. 구성은 [reports/3_final_judgment.md](../reports/3_final_judgment.md) 5장 참고.
- 생성 영상과 합성 영상은 데이터 폴더(`AITRACE_DATA/raw/modern/ext`, `AITRACE_DATA/fusion`)에만 있고 저장소에는 넣지 않는다.
