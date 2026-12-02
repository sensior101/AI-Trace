"""지표·창 구성 단위 테스트 (손으로 계산한 값과 비교)."""
import math

import numpy as np
import pytest

from ml import metrics as M
from ml.windows import WIN, build_windows, segment_bounds, true_intervals


def test_f1_hand():
    r = M.f1_score([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])  # tp2 fp1 fn1
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_auroc_hand():
    # 양성 점수 0.8, 0.4 / 음성 0.6, 0.2 → 4쌍 중 3쌍이 맞음 = 0.75
    assert M.auroc([1, 1, 0, 0], [0.8, 0.4, 0.6, 0.2]) == pytest.approx(0.75)
    assert M.auroc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)  # 동점
    assert math.isnan(M.auroc([1, 1], [0.1, 0.2]))


def test_ece_hand():
    # 0.9로 예측한 4개 중 2개만 양성 → |0.9-0.5|=0.4, 0.1로 예측한 2개 모두 음성 → |0.1-0|=0.1
    # 가중 평균 = 4/6*0.4 + 2/6*0.1 = 0.3
    assert M.ece([0.9, 0.9, 0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0, 0, 0]) == pytest.approx(0.3)


def test_temporal_iou_hand():
    assert M.temporal_iou([(2, 5)], [(3, 6)]) == pytest.approx(2 / 4)
    assert M.temporal_iou([], []) == 1.0
    assert M.temporal_iou([(0, 1)], []) == 0.0
    assert M.temporal_iou([(0, 2), (4, 6)], [(1, 5)]) == pytest.approx(2 / 6)


def test_merge_and_boundary_hand():
    bounds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    pred = M.merge_positive(bounds, [False, True, True, False, True])
    assert pred == [(1, 3), (4, 5)]
    be = M.boundary_errors(pred, [(1.5, 3.25), (7, 8)])
    assert sorted(be["errors"]) == pytest.approx([0.25, 0.5])
    assert be["unmatched_pred"] == 1 and be["unmatched_true"] == 1


ENTRY = {"duration_s": 3.5, "sources": [
    {"id": "real_a", "src_start_s": 0, "start_s": 0.0, "end_s": 1.25, "label": 0},
    {"id": "ai_b", "src_start_s": 0, "start_s": 1.25, "end_s": 3.5, "label": 1}]}


def test_windows_targets_and_mask():
    times = np.arange(14) / 4  # 3.5초 × 4fps
    valid = np.ones(14, bool)
    valid[5] = False  # 1.25초 프레임 디코딩 실패
    w = build_windows("v", 3.5, times, valid, ENTRY)
    assert segment_bounds(3.5) == [(0, 1), (1, 2), (2, 3), (3, 3.5)]
    # 구간 1 = [1,2): 원래 프레임 8개(1.0~1.875) 중 1.25초 이후 6개가 AI → 0.75
    assert w.target.tolist() == pytest.approx([0.0, 0.75, 1.0, 1.0])
    assert w.mask.shape == (4, WIN)
    # 구간 0의 창: -0.5, -0.25는 영상 밖 → 가림. 0, 0.25 ... 1.25(실패) → 가림
    assert w.mask[0].tolist() == [False, False, True, True, True, True, True, False]
    assert w.in_seg[0].tolist() == [False, False, True, True, True, True, False, False]
    # 마지막 구간 [3,3.5): 3.5 이상은 영상 밖
    assert w.in_seg[3].sum() == 2 and w.mask[3, -2:].tolist() == [False, False]
    assert w.frame_y[1].tolist() == [0, 0, 0, -1, 1, 1, 1, 1]  # 0.5, 0.75, 1.0, (1.25 가림), 1.5 ...
    assert true_intervals(ENTRY) == [(1.25, 3.5)]


def test_evaluate_runs():
    v = {"ratio": np.array([0.0, 0.75, 1.0, 1.0]), "prob": np.array([0.1, 0.9, 0.95, 0.4]),
         "bounds": segment_bounds(3.5), "true": [(1.25, 3.5)], "control": None}
    r = M.evaluate([v], threshold=0.5)
    assert r["segment_f1"] == pytest.approx(0.8)          # tp2 fp0 fn1
    # 예측 [1,3) 2초, 정답 [1.25,3.5) 2.25초, 교집합 1.75 → 합집합 2+2.25-1.75 = 2.5
    assert r["temporal_iou"] == pytest.approx(1.75 / 2.5)
    assert r["boundary_mae_s"] == pytest.approx((0.25 + 0.5) / 2)
