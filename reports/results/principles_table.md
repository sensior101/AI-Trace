# AI 흔적 원칙 후보 검증

실제 89개, AI 75개 (원본 해상도, 가운데 384px 크롭)

AUROC > 0.5: 값이 클수록 AI, < 0.5: 값이 작을수록 AI. 방향 일관 = 모든 실제×AI 그룹 쌍에서 같은 방향.

| 후보 | 전체 AUROC | 그룹 쌍별 AUROC | 방향 일관 | 실제를 망가뜨렸을 때 AI쪽으로 이동 (crf35/half/grade/denoise) |
|---|---|---|---|---|
| 센서 노이즈 양 (평탄 영역 잔차 표준편차) | 0.47 | kinetics×wan21 0.22, kinetics×genvideo 0.81, phone×wan21 0.37, phone×genvideo 0.90 | 아니오 | 70% / 61% / 55% / 75% |
| 노이즈의 프레임 간 상관 (실제 센서 노이즈는 무작위 → 낮음) | 0.43 | kinetics×wan21 0.38, kinetics×genvideo 0.45, phone×wan21 0.46, phone×genvideo 0.50 | 아니오 | 42% / 44% / 61% / 46% |
| 주파수 격자 피크 (업샘플링 규칙 무늬) | 0.40 | kinetics×wan21 0.36, kinetics×genvideo 0.59, phone×wan21 0.24, phone×genvideo 0.45 | 아니오 | 57% / 19% / 58% / 52% |
| 세부 질감 깜빡임 (고주파 에너지의 시간 변동) | 0.57 | kinetics×wan21 0.63, kinetics×genvideo 0.57, phone×wan21 0.55, phone×genvideo 0.47 | 아니오 | 62% / 58% / 58% / 55% |
| 움직임 불일치 (광류로 옮긴 이전 프레임과의 오차 / 질감량) | 0.62 | kinetics×wan21 0.69, kinetics×genvideo 0.62, phone×wan21 0.57, phone×genvideo 0.51 | 예 | 37% / 28% / 53% / 37% |
| 선명도 (라플라시안 분산, log) | 0.53 | kinetics×wan21 0.32, kinetics×genvideo 0.68, phone×wan21 0.57, phone×genvideo 0.82 | 아니오 | 9% / 4% / 91% / 38% |
| 선명 영역 비율 (초점 분포) | 0.53 | kinetics×wan21 0.59, kinetics×genvideo 0.41, phone×wan21 0.63, phone×genvideo 0.45 | 아니오 | 57% / 13% / 64% / 65% |

## 그룹별 중앙값

| 후보 | real_kinetics | real_phone | ai_wan21 | ai_genvideo |
|---|---|---|---|---|
| noise_level | 0.392 | 0.289 | 0.0654 | 1.06 |
| noise_tcorr | 0.402 | 0.284 | 0.19 | 0.352 |
| grid_peak | 1.25 | 1.27 | 1.24 | 1.25 |
| hf_flicker | 0.0517 | 0.0756 | 0.0899 | 0.0681 |
| warp_error | 0.294 | 0.382 | 0.46 | 0.401 |
| sharpness | 5.52 | 3.95 | 4.71 | 6.44 |
| detail_ratio | 0.219 | 0.202 | 0.279 | 0.183 |

## 해상도 (교란 확인용)

- real_kinetics: 57개, 높이 중앙값 360px
- real_phone: 32개, 높이 중앙값 1280px
- ai_wan21: 46개, 높이 중앙값 480px
- ai_genvideo: 29개, 높이 중앙값 320px
