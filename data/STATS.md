# 데이터셋 통계

`uv run python -m data.validate`가 생성한다. 손으로 고치지 않는다.

## 원본

| split | 실제 | AI |
|---|---|---|
| train | 714 | 465 |
| val | 129 | 97 |
| test | 186 | 208 |

생성기별 AI 원본: Crafter 19, Gen2 19, HotShot 19, Lavie 19, ModelScope 19, MoonValley 19, MorphStudio 19, Show_1 18, Sora 18, Wan2.1 80, WildScrape 11, cogvideox15 30, easyanimate 25, easyanimate_i2v 20, gen3 40, hunyuan 30, jimeng 40, kling 40, ltx 25, ltx_i2v 20, luma 40, pika 25, pyramidflow 25, sora 40, vidu 40, wan21_bench 30, wan_api 40

장르(CLIP zero-shot): 실제 people 406, object 364, animal 150, other 51, city 34, landscape 24 / AI people 253, object 228, animal 155, city 74, landscape 36, other 24

## 혼합 영상

| split | 일반 | C1 실제+실제 | C2 AI+AI | C3 무편집 | C4 같은 장르 | 합계 |
|---|---|---|---|---|---|---|
| train | 1155 | 210 | 210 | 210 | 315 | 2100 |
| val | 247 | 45 | 45 | 46 | 67 | 450 |
| test | 247 | 45 | 45 | 46 | 67 | 450 |

- 길이: 평균 35.8s, 최소 2.0s, 최대 75.2s, 총 29.82시간
- AI 시간 비율(전체): 0.516
- 일반·C4 혼합의 조각 길이 중앙값: 실제 2.50s / AI 2.50s (평균 3.23 / 3.60) — 편집 리듬이 단서가 되지 않게 맞춤
- AI 구간 위치(시간 비중): 앞 0.32 · 중간 0.34 · 뒤 0.34

## 렌더 표본 검사

- 통과 `v2_val_mix_00017`: 406프레임, 경계 22개 정확
- 통과 `v2_test_mix_00042`: 409프레임, 경계 19개 정확
- 통과 `train_c4_00165`: 325프레임, 경계 13개 정확
- 통과 `v2_train_mix_00060`: 119프레임, 경계 7개 정확
- 통과 `v3_train_c3r_00294`: 20프레임, 경계 1개 정확
- 통과 `v3_train_mix_00190`: 305프레임, 경계 7개 정확
