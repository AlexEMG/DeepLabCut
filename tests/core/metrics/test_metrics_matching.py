#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/main/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests the greedy matching of predictions to ground truth."""

from __future__ import annotations

import numpy as np
import pytest

from deeplabcut.core.metrics import matching


def _poses(offsets: list[float], score: float = 1.0) -> np.ndarray:
    square = np.array([[100, 100], [200, 100], [100, 200], [200, 200]], dtype=float)
    poses = np.zeros((len(offsets), 4, 3))
    for i, dx in enumerate(offsets):
        poses[i, :, :2] = square + [dx, 0]
        poses[i, :, 2] = score
    return poses


@pytest.mark.parametrize(
    "oks_matrix, oks_threshold, expected_gt, expected_gt_no_fallback",
    [
        # both preds prefer GT 0; with the fallback, the second is matched to GT 1
        ([[0.9, 0.1], [0.8, 0.7]], 0.0, [0, 1], [0, None]),
        ([[0.9, 0.1], [0.8, 0.7]], 0.5, [0, 1], [0, None]),
        # the remaining GT is below the threshold: the second pred stays unmatched
        ([[0.9, 0.1], [0.8, 0.7]], 0.75, [0, None], [0, None]),
        # NaN entries are never matched
        ([[0.9, np.nan], [0.8, np.nan]], 0.0, [0, None], [0, None]),
        # more predictions than GT
        ([[0.9, 0.2], [0.8, 0.7], [0.6, 0.5]], 0.0, [0, 1, None], [0, None, None]),
        # each pred prefers a different GT: the fallback makes no difference
        ([[0.9, 0.1], [0.2, 0.7]], 0.0, [0, 1], [0, 1]),
    ],
)
@pytest.mark.parametrize("fallback_to_unmatched", [True, False])
def test_match_greedy_oks(oks_matrix, oks_threshold, expected_gt, expected_gt_no_fallback, fallback_to_unmatched):
    oks_matrix = np.asarray(oks_matrix)
    gt = _poses([0.0, 20.0], score=2.0)
    pred = _poses([0.0] * len(oks_matrix))
    if not fallback_to_unmatched:
        expected_gt = expected_gt_no_fallback

    matches = matching.match_greedy_oks(
        gt,
        pred,
        oks_matrix=oks_matrix,
        oks_threshold=oks_threshold,
        fallback_to_unmatched=fallback_to_unmatched,
    )

    for match, oks, gt_idx in zip(matches, oks_matrix, expected_gt, strict=True):
        if gt_idx is None:
            assert match.gt is None
            assert match.oks == 0.0
        else:
            np.testing.assert_array_equal(match.gt, gt[gt_idx])
            assert match.oks == oks[gt_idx]
