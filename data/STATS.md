# 데이터셋 통계

`uv run python -m data.validate`가 생성한다. 손으로 고치지 않는다.

## 원본

| split | 실제 | AI |
|---|---|---|
| train | 126 | 122 |
| val | 27 | 29 |
| test | 27 | 29 |

생성기별 AI 원본: Crafter 19, Gen2 19, HotShot 19, Lavie 19, ModelScope 19, MoonValley 19, MorphStudio 19, Show_1 18, Sora 18, WildScrape 11

장르(CLIP zero-shot): 실제 people 95, object 45, animal 33, other 7 / AI people 56, animal 52, object 41, city 19, other 8, landscape 4

## 혼합 영상

| split | 일반 | C1 실제+실제 | C2 AI+AI | C3 무편집 | C4 같은 장르 | 합계 |
|---|---|---|---|---|---|---|
| train | 385 | 70 | 70 | 70 | 105 | 700 |
| val | 82 | 15 | 15 | 16 | 22 | 150 |
| test | 82 | 15 | 15 | 16 | 22 | 150 |

- 길이: 평균 35.9s, 최소 2.0s, 최대 72.8s, 총 9.98시간
- AI 시간 비율(전체): 0.488
- 일반·C4 혼합의 조각 길이 중앙값: 실제 2.50s / AI 2.50s (평균 3.33 / 3.22) — 편집 리듬이 단서가 되지 않게 맞춤
- AI 구간 위치(시간 비중): 앞 0.33 · 중간 0.33 · 뒤 0.34

## 렌더 표본 검사

- 통과 `test_mix_00864`: 160프레임, 경계 8개 정확
- 통과 `train_c2_00394`: 336프레임, 경계 9개 정확
- 통과 `val_mix_00776`: 475프레임, 경계 17개 정확
- 통과 `test_mix_00911`: 452프레임, 경계 16개 정확
- 통과 `train_mix_00430`: 298프레임, 경계 13개 정확
- 통과 `train_mix_00041`: 318프레임, 경계 9개 정확
- 통과 `train_c4_00265`: 234프레임, 경계 5개 정확
- 통과 `test_mix_00988`: 228프레임, 경계 8개 정확
