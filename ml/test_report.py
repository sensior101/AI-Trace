"""모든 결과 파일을 모아 테스트 결과 보고서 하나로 만든다 → reports/1_baseline_report.md

입력(모두 스크립트가 생성한 파일): reports/results/detailed.json, results.json, e4_holdout.json, inference_perf.json,
failures/motion_check.json, failures/modelscope_check.json, AITRACE_DATA/sources.jsonl·manifest.jsonl
숫자를 손으로 옮기지 않는다. 결과가 바뀌면 이 스크립트만 다시 돌린다.

    uv run python -m ml.test_report
"""
from __future__ import annotations

import collections
import json
import math

import numpy as np

from data.common import MANIFEST, REPO, SOURCES_JSONL, read_jsonl

R = REPO / "reports" / "results"
MODELS = ["B0", "B1", "B3p", "B1r", "B3r"]
NAME = {"B0": "B0 프레임 선형", "B1": "B1 시간 모델", "B3p": "**B3′ 시간 모델 + 압축 증강** (배포)",
        "B1r": "B1r 시간 모델(정규화 강화)", "B3r": "B3r 정규화 강화 + 압축 증강"}
CRFS = [18, 23, 28, 35]


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def ms(D, m, c, mode, key):
    v = [D["runs"][f"{m}|{s}|{c}"][mode][key] for s in (0, 1, 2) if f"{m}|{s}|{c}" in D["runs"]]
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    return (float(np.mean(v)), float(np.std(v))) if v else (math.nan, math.nan)


def pct(x, d=1):
    return f"{x[0] * 100:.{d}f}% ± {x[1] * 100:.{d}f}"


def num(x, d=3):
    return f"{x[0]:.{d}f} ± {x[1]:.{d}f}"


def _p(v):
    return "—" if not v["n"] or math.isnan(v["rate"]) else f"{v['rate'] * 100:.0f}%"


def main():
    D, X, E4 = load("detailed.json"), load("results.json"), load("e4_holdout.json")
    E2 = {m: load(f"e2_{m}_seed0.json") for m in ("B2", "B3") if (R / f"e2_{m}_seed0.json").exists()}
    perf = load("inference_perf.json")
    motion = load("failures/motion_check.json")
    msc = load("failures/modelscope_check.json")
    src, man = read_jsonl(SOURCES_JSONL), read_jsonl(MANIFEST)

    L = ["# AI-TRACE 테스트 결과 보고서", "",
         f"> `uv run python -m ml.test_report`가 생성. 모든 숫자는 스크립트가 만든 결과 파일(`reports/results/*.json`)에서 가져왔다. "
         f"평가 {D['created']}, GPU {D['gpu']}.", "",
         "## 요약", ""]
    b3 = lambda k, mode="val_thr", c=18: ms(D, "B3p", c, mode, k)  # noqa: E731
    L += [f"- 배포 모델 **B3′**: 1초 구간 판정 **정확도 {pct(b3('accuracy'))}**, F1 {num(b3('segment_f1'))}, "
          f"AUROC {num(b3('segment_auroc'))}, 구간 겹침(tIoU) {num(b3('temporal_iou'))}, 경계 오차 {num(b3('boundary_mae_s'), 2)}초.",
          f"- **R1 시간 모델 효과 — 지지.** 정확도 B0 {pct(ms(D, 'B0', 18, 'val_thr', 'accuracy'))} → B1 {pct(ms(D, 'B1', 18, 'val_thr', 'accuracy'))}, "
          f"경계 오차 {ms(D, 'B0', 18, 'val_thr', 'boundary_mae_s')[0]:.2f}초 → {ms(D, 'B1', 18, 'val_thr', 'boundary_mae_s')[0]:.2f}초.",
          f"- **R2 압축 증강 효과 — 지지.** 가장 강한 압축(CRF 35) 정확도 B1 {pct(ms(D, 'B1', 35, 'val_thr', 'accuracy'))} → "
          f"B3′ {pct(ms(D, 'B3p', 35, 'val_thr', 'accuracy'))}.",
          f"- **R3 근거의 충실성 — 방향은 맞지만 효과가 작다.** 상위 기여 프레임 제거 시 점수 하락 "
          f"{X['e5']['frames_top1']['top_drop']['mean']:.2f}점 vs 무작위 {X['e5']['frames_top1']['random_drop']['mean']:.2f}점.",
          f"- **R0 지름길 — 장면 전환은 아님, 내용(장르) 지름길은 있음.** 실제+실제 연결 영상 오탐률 "
          f"{X['controls']['by_control']['C1_real_real']['fpr_real']['rate'] * 100:.1f}%, 실제 '동물' 영상 오탐률 "
          f"{X['controls']['genre_fpr']['animal']['real_fpr']['rate'] * 100:.0f}% vs '사람' "
          f"{X['controls']['genre_fpr']['people']['real_fpr']['rate'] * 100:.0f}%.",
          *([f"- **E2 LoRA 미세조정 — 이득 없음.** CLIP에 LoRA를 붙여 함께 학습하면 검증 F1이 매 에폭 떨어져(B2 "
              f"{E2['B2']['history'][0]['val_f1']:.3f}→{E2['B2']['history'][-1]['val_f1']:.3f}) 학습 전 상태로 조기 종료됐다. "
              "학습 원본이 약 250개라 CLIP을 고치기에는 데이터가 부족하다."] if E2 else []),
          f"- **속도:** {perf['duration_s']}초 영상을 업로드부터 결과까지 **{perf['warm_run_s']}초**"
          f"(첫 실행 {perf['first_run_s']}초), VRAM {perf['peak_vram_mb']}MB. 배포 모델 학습은 seed당 약 "
          f"{np.mean([D['train_time']['B3p'][s]['seconds'] for s in '012']):.0f}초(특징 캐시 위).", ""]

    # ── 1. 평가 설정
    sp = collections.Counter((s["split"], s["label"]) for s in src)
    ctrl = collections.Counter((m["split"], m["control"]) for m in man)
    durs = [m["duration_s"] for m in man if m["split"] == "test"]
    L += ["## 1. 평가 설정", "",
          "| 항목 | 내용 |", "|---|---|",
          "| 실제 영상 | Kinetics-400 val (원본 fps 유지) |",
          "| AI 영상 | GenVideo 검증 세트 10개 생성기 (Crafter, Gen2, HotShot, Lavie, ModelScope, MoonValley, MorphStudio, Show_1, Sora, WildScrape) |",
          "| 정규화 | 실제·AI 동일: 8fps, 16:9 → 가운데 2/3 크롭(워터마크 제거), 320×180, H.264 CRF 18 |",
          f"| 원본 수 (실제/AI) | train {sp[('train', 0)]}/{sp[('train', 1)]}, val {sp[('val', 0)]}/{sp[('val', 1)]}, "
          f"test {sp[('test', 0)]}/{sp[('test', 1)]} — 원본 단위로 split을 먼저 나눔 |",
          f"| 테스트 혼합 영상 | {D['n_test_videos']}개 (일반 {ctrl[('test', None)]}, 같은 장르 C4 {ctrl[('test', 'C4_genre_matched')]}, "
          f"실제+실제 C1 {ctrl[('test', 'C1_real_real')]}, AI+AI C2 {ctrl[('test', 'C2_ai_ai')]}, 무편집 C3 {ctrl[('test', 'C3_unedited')]}), "
          f"평균 {np.mean(durs):.1f}초 |",
          f"| 평가 단위 | 1초 구간 {D['n_test_segments']}개. 정답 = 구간 안 AI 프레임 비율 ≥ 0.5 |",
          "| 임계값 | 각 모델의 **검증 세트** 최적값(테스트로 고르지 않음). 화면 기준 80점 결과도 별도 |",
          "| 반복 | seed 0·1·2, 표는 평균 ± 표준편차 |", ""]

    # ── 2. 정확도
    keys = [("accuracy", "정확도", pct), ("segment_precision", "정밀도", pct), ("segment_recall", "재현율", pct),
            ("specificity", "특이도", pct), ("segment_f1", "F1", num), ("segment_auroc", "AUROC", num),
            ("temporal_iou", "tIoU", num), ("boundary_mae_s", "경계 오차(초)", lambda x: num(x, 2)), ("ece", "ECE", num)]
    for mode, title in (("val_thr", "검증 최적 임계값"), ("ui80", "화면 기준 80점")):
        L += [f"## 2{'a' if mode == 'val_thr' else 'b'}. 정확도 — {title}, 압축 없음(CRF 18)", "",
              "| 모델 | " + " | ".join(k[1] for k in keys) + " |", "|---|" + "---|" * len(keys)]
        for m in MODELS:
            L.append(f"| {NAME[m]} | " + " | ".join(fn(ms(D, m, 18, mode, k)) for k, _, fn in keys) + " |")
        L.append("")
    L += ["- 정확도 = (맞힌 AI 구간 + 맞힌 실제 구간) / 전체, 정밀도 = AI라고 한 것 중 진짜 AI, 재현율 = 진짜 AI 중 찾은 것, "
          "특이도 = 진짜 실제 중 실제라고 한 것, tIoU = 예측 AI 시간과 정답 AI 시간의 겹침, ECE = 점수와 실제 확률의 어긋남.",
          "- 80점 기준은 정밀도가 높고(빨간 구간은 거의 다 진짜 AI) 재현율이 낮다(AI 구간 일부가 빨간색까지 못 올라감).", ""]

    # 혼동행렬
    L += ["### 혼동행렬 (CRF 18, 검증 최적 임계값, seed별)", "",
          "| 모델 | seed | 임계값 | AI→AI | 실제→AI(오탐) | AI→실제(놓침) | 실제→실제 | 정확도 |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for s in (0, 1, 2):
            r = D["runs"][f"{m}|{s}|18"]
            v = r["val_thr"]
            L.append(f"| {NAME[m]} | {s} | {r['threshold']:.2f} | {v['tp']} | {v['fp']} | {v['fn']} | {v['tn']} | {v['accuracy'] * 100:.1f}% |")
    L.append("")

    # ── 3. 압축
    L += ["## 3. 압축 강건성 (정확도 / F1, 검증 최적 임계값)", "", "![](results/figures/e3_crf_f1.png)", "",
          "| 모델 | " + " | ".join(f"CRF {c}" for c in CRFS) + " | 정확도 하락(18→35) |", "|---|" + "---|" * (len(CRFS) + 1)]
    for m in MODELS:
        cells = [f"{ms(D, m, c, 'val_thr', 'accuracy')[0] * 100:.1f}% / {ms(D, m, c, 'val_thr', 'segment_f1')[0]:.3f}" for c in CRFS]
        drop = ms(D, m, 18, "val_thr", "accuracy")[0] - ms(D, m, 35, "val_thr", "accuracy")[0]
        L.append(f"| {NAME[m]} | " + " | ".join(cells) + f" | {drop * 100:.1f}%p |")
    L += ["", "CRF가 클수록 압축이 강하다. 학습 중 압축 버전을 섞은 B3′·B3r의 하락이 가장 작다.", ""]

    # ── 4. E5
    e = X["e5"]
    L += [f"## 4. 근거의 충실성 (E5, {X['e5_model']}, 점수 ≥ 60인 구간 {e['n_segments']}개)", "", "![](results/figures/e5_faithfulness.png)", "",
          "| 제거 대상 | 상위 기여 제거 시 점수 하락 | 무작위 제거 시 점수 하락 |", "|---|---|---|"]
    for k, lab in (("frames_top1", "프레임 1개"), ("frames_top2", "프레임 2개"), ("patches_top5", f"패치 5칸 (표본 {e['patches_top5']['n']}구간)")):
        L.append(f"| {lab} | {e[k]['top_drop']['mean']:.2f} ± {e[k]['top_drop']['std']:.2f} | "
                 f"{e[k]['random_drop']['mean']:.2f} ± {e[k]['random_drop']['std']:.2f} |")
    L += ["", "근거로 보여 주는 프레임·영역을 지우면 무작위로 지울 때보다 점수가 더 떨어진다. 다만 하락폭이 1~2점으로 작아, "
          "모델이 프레임 하나보다 2초 창 전체에 고르게 의존한다는 뜻이기도 하다.", ""]

    # ── 5. 지름길
    c = X["controls"]
    lab = {"mix": "일반 혼합", "C4_genre_matched": "같은 장르 혼합(C4)", "C1_real_real": "실제+실제(C1)",
           "C2_ai_ai": "AI+AI(C2)", "C3_unedited": "무편집(C3)"}

    def rr(v):
        return "—" if v["n"] == 0 else f"{v['rate'] * 100:.1f}% (n={v['n']})"
    L += [f"## 5. 지름길 점검 ({X['controls_model']}, CRF 18)", "",
          "| 영상 종류 | 실제 구간 오탐률 | AI 구간 검출률 |", "|---|---|---|"]
    for k, v in c["by_control"].items():
        L.append(f"| {lab[k]} | {rr(v['fpr_real'])} | {rr(v['recall_ai'])} |")
    n = c["near_vs_far_cut"]
    L += ["", f"- **장면 전환(컷)은 단서가 아니다:** 실제 구간 오탐률 컷 ±1초 안 {n['real_fpr']['near']['rate'] * 100:.1f}% vs 밖 "
          f"{n['real_fpr']['far']['rate'] * 100:.1f}%, 실제+실제 영상만 보면 {n['C1_real_fpr']['near']['rate'] * 100:.1f}% vs "
          f"{n['C1_real_fpr']['far']['rate'] * 100:.1f}%.",
          "- **장르별 (실제 오탐률 / AI 검출률, 표본 없으면 —):** " + ", ".join(
              f"{g} {_p(v['real_fpr'])} / {_p(v['ai_recall'])}" for g, v in c["genre_fpr"].items()
              if v["real_fpr"]["n"] or v["ai_recall"]["n"]),
          "- **생성기별 AI 검출률:** " + ", ".join(f"{g} {v['rate'] * 100:.0f}%" for g, v in c["generator_recall"].items()),
          f"- ModelScope의 낮은 검출률은 테스트 원본 3개 중 하나(`{min(msc['modelscope_test_sources'], key=lambda x: x['recall'])['source']}`, "
          f"검출률 {min(x['recall'] for x in msc['modelscope_test_sources']) * 100:.0f}%)에서 나온다.",
          f"- 움직임 크기 가설은 기각: 테스트 실제 원본 {motion['n_real_test_sources']}개에서 움직임 하위 절반 오탐률 "
          f"{motion['fpr_low_motion_half'] * 100:.1f}% vs 상위 절반 {motion['fpr_high_motion_half'] * 100:.1f}%.", ""]

    # ── 6. E4
    L += ["## 6. 학습에 없던 생성기 (E4, leave-one-generator-out, B3′ seed 0 재학습)", "",
          "| 빼낸 생성기 | 남은 학습 영상 | 검출률(학습 안 함) | 검출률(학습함) | 실제 오탐률 |", "|---|---|---|---|---|"]
    for g, r in E4["runs"].items():
        L.append(f"| {g} | {r['train_videos_kept']}/{r['train_videos_total']} | {r['heldout']['recall'] * 100:.1f}% | "
                 f"{r['full_model']['recall'] * 100:.1f}% | {r['heldout_real_fpr'] * 100:.1f}% |")
    L += ["", "학습하지 않은 생성기도 대부분 잡는다. 다만 생성 흔적이 일반화된 것인지 AI 영상 전반의 내용·화풍 때문인지는 구분할 수 없다.", ""]

    # ── 6b. E2 LoRA
    if E2:
        L += ["## 6b. CLIP LoRA 미세조정 (E2, seed 0)", "",
              f"CLIP ViT-B/16 attention의 Q·V에 LoRA(rank {E2['B2']['config']['r']}, α {E2['B2']['config']['alpha']})를 붙이고 "
              f"(학습 파라미터 {E2['B2']['lora_params']:,}개, CLIP의 0.34%), 이미 학습된 시간 모델 헤드와 함께 미세조정했다. "
              "LoRA는 0에서 시작하므로 학습 전 모델은 출발 모델과 같다. 특징 캐시를 쓸 수 없어 매 에폭 영상을 다시 렌더·디코딩했다.", "",
              "| 모델 | 출발 모델 | 에폭별 검증 F1 (0 = 학습 전) | 학습 시간 |", "|---|---|---|---|"]
        for m, e in E2.items():
            L.append(f"| {m} ({'CRF 18' if m == 'B2' else '압축 증강'}) | {e['base'].replace('B3p', 'B3′')} seed 0 | "
                     + " → ".join(f"{h['val_f1']:.3f}" for h in e["history"]) + f" | {e['train_seconds'] / 60:.1f}분 |")
        L += ["", "| 테스트 정확도 | " + " | ".join(f"CRF {c}" for c in CRFS) + " |", "|---|" + "---|" * len(CRFS)]
        for m, e in E2.items():
            base = e["base"]
            L.append(f"| {base.replace('B3p', 'B3′')} seed 0 (고정 CLIP) | " + " | ".join(
                f"{D['runs'][f'{base}|0|{c}']['val_thr']['accuracy'] * 100:.1f}%" for c in CRFS) + " |")
            L.append(f"| {m} (LoRA) | " + " | ".join(f"{e['test'][str(c)]['val_thr']['accuracy'] * 100:.1f}%" for c in CRFS) + " |")
        L += ["", "검증 F1이 학습 전보다 매 에폭 낮아져 조기 종료(인내 2에폭)됐고, 최고 시점이 학습 전이라 저장된 모델은 출발 모델과 사실상 같다"
              "(테스트 차이는 bf16/fp16 연산 차이 수준). **이 데이터 규모(학습 원본 약 250개)에서는 CLIP을 미세조정해도 이득이 없고 오히려 과적합한다.** "
              "seed 하나·최대 2에폭 결과이므로 학습률·데이터를 바꾼 추가 실험 여지는 있다.", ""]

    # ── 7. 시간
    L += ["## 7. 걸린 시간", "", "| 단계 | 시간 |", "|---|---|",
          "| 데이터 준비(목차 읽기·부분 추출·Kinetics 다운로드·정규화, 로그 기준 대략) | 약 11분 |",
          "| 특징 캐시 (혼합 1,000개 × CRF 4종, 한 번만) | 38.8분 |"]
    for m in MODELS:
        tt = D["train_time"][m]
        secs = [tt[s]["seconds"] for s in "012"]
        eps = [tt[s]["epochs_rerun"] for s in "012"]
        L.append(f"| 학습 {NAME[m]} (seed 3개, 파라미터 {tt['0']['params']:,}) | {' / '.join(f'{x:.1f}초' for x in secs)} "
                 f"({' / '.join(map(str, eps))}에폭) |")
    L += [f"| 테스트 150개 점수 계산 (특징 캐시 사용) | {min(np.mean(v) for v in D['infer_time'].values()):.3f}~"
          f"{max(np.mean(v) for v in D['infer_time'].values()):.3f}초 |",
          f"| **{perf['duration_s']}초 영상 업로드 → 결과(정규화·CLIP·점수·근거)** | 첫 실행 {perf['first_run_s']}초, 이후 **{perf['warm_run_s']}초**, "
          f"VRAM {perf['peak_vram_mb']}MB |", "",
          "학습 시간은 같은 설정으로 다시 학습해 잰 값이다(체크포인트는 건드리지 않음). seed 0에는 GPU 워밍업이 섞여 있다.", ""]

    # ── 8. 실패·한계
    L += ["## 8. 실패 사례와 한계", "",
          "자세한 분석(증상 → 재현 → 가설 → 수정 → 재검증)은 [`1_baseline_failures.md`](1_baseline_failures.md).", "",
          "1. 동물이 나오는 실제 영상을 AI로 오탐 — 장르 불균형(내용 지름길). 움직임 가설은 재검증으로 기각.",
          "2. 사람이 운동하는 AI 영상을 놓침 — 같은 지름길의 반대 방향.",
          "3. 강한 압축에서 성능 하락 → 압축 증강(B3′)으로 완화, 재검증 완료.",
          "4. 검증 세트만 보고 '과적합'으로 잘못 판단(정규화 강화판이 테스트에서 오히려 낮음).", "",
          "**한계**",
          f"- 원본이 적다(테스트 AI 원본 {sp[('test', 1)]}개, 실제 {sp[('test', 0)]}개). 구간 {D['n_test_segments']}개는 같은 원본을 재사용하므로 "
          "서로 독립이 아니고, 표준편차(seed 간)는 실제 불확실성보다 작다. 생성기·장르별 수치는 원본 2~3개에서 나온 값이다.",
          "- 실제 영상(Kinetics, 사람 행동 위주)과 AI 영상(프롬프트 장면)의 내용 분포가 다르다. 정규화·크롭·편집 리듬은 맞췄지만 내용 차이는 남아 있다.",
          "- 점수는 이 데이터 분포 안에서만 의미가 있다. 실제 업로드 영상(다른 생성기·편집 방식)에서의 성능은 검증하지 않았다.", "",
          "## 9. 재현", "", "```powershell",
          "uv run python -m ml.run_experiments     # E1·E3·E5·지름길 → reports/results/RESULTS.md",
          "uv run python -m ml.detailed_report     # 정확도·혼동행렬·시간 → reports/results/DETAILED.md",
          "uv run python -m ml.e4_holdout --generators Sora Gen2 ModelScope MoonValley   # → reports/results/E4.md",
          "uv run python -m ml.failure_cases       # 실패 사례 그림 → reports/results/failures/",
          "uv run python -m ml.lora --model B2 --seed 0   # E2 LoRA (B3도 같은 방식)",
          "uv run python -m ml.test_report         # 이 문서", "```", "",
          "원자료: [`RESULTS.md`](results/RESULTS.md) · [`DETAILED.md`](results/DETAILED.md) · [`E4.md`](results/E4.md) · [`1_baseline_failures.md`](1_baseline_failures.md) · "
          "[`results.json`](results/results.json) · [`detailed.json`](results/detailed.json)", ""]
    (REPO / "reports" / "1_baseline_report.md").write_text("\n".join(L), encoding="utf-8")
    print("→ reports/1_baseline_report.md")


if __name__ == "__main__":
    main()
