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
"""Tests for deeplabcut.refine_training_dataset.tracklets.TrackletManager."""

import pickle
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from deeplabcut.pose_estimation_pytorch.apis.tracklets import build_tracklets
from deeplabcut.refine_training_dataset.tracklets import TrackletManager

CONFIG = {"individuals": ["a", "b"], "multianimalbodyparts": ["nose", "ear"], "uniquebodyparts": ["led"]}
HEADER = pd.MultiIndex.from_product(
    [["DLC"], ["nose", "ear", "led"], ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]
)


@pytest.mark.parametrize("auto_fill", [True, False])
def test_load_tracklets_with_integer_keyed_single_track(tmp_path, auto_fill):
    """The "single" track of unique bodyparts is keyed by frame index, not by frame key.

    Synthetic tracklets, with one flat row per frame covering every header column.
    """
    animal = np.array([1.0, 2.0, 0.9, 3.0, 4.0, 0.9, np.nan, np.nan, np.nan])
    single = np.array([np.nan] * 6 + [5.0, 6.0, 0.9])
    tracklets = {
        "header": HEADER,
        0: {"frame0": animal, "frame1": animal, "frame2": animal},
        "single": {0: single, 1: single, 2: single, 3: single},
    }
    pickle_file = tmp_path / "tracklets.pickle"
    with pickle_file.open("wb") as f:
        pickle.dump(tracklets, f)

    with patch("deeplabcut.utils.auxiliaryfunctions.read_config", return_value=CONFIG):
        manager = TrackletManager("config.yaml", min_tracklet_len=0)
    manager.load_tracklets_from_pickle(str(pickle_file), auto_fill=auto_fill)

    assert manager.nframes == 4
    # The rows are ordered differently with and without auto_fill
    assert any(np.array_equal(row, [5.0] * 4) for row in manager.xy[:, :, 0])  # the unique bodypart


def _load(tmp_path, tracklets, auto_fill):
    pickle_file = tmp_path / "tracklets.pickle"
    with pickle_file.open("wb") as f:
        pickle.dump(tracklets, f)
    with patch("deeplabcut.utils.auxiliaryfunctions.read_config", return_value=CONFIG):
        manager = TrackletManager("config.yaml", min_tracklet_len=0)
    manager.load_tracklets_from_pickle(str(pickle_file), auto_fill=auto_fill)
    return manager


def _animal(offset):
    return np.array([[offset, offset, 0.9, -1], [offset + 1, offset + 1, 0.8, -1]])


@pytest.mark.parametrize("auto_fill", [True, False])
def test_load_tracklets_built_from_assemblies(tmp_path, auto_fill):
    """Tracklets built by the PyTorch engine hold `(n_bodyparts, 4)` poses per frame,
    and the unique bodyparts' track `(n_unique_bodyparts, 3)` poses (synthetic data)."""
    assemblies = {i: [_animal(10.0), _animal(100.0)] for i in range(4)}
    assemblies[2] = [_animal(10.0)]  # the second animal is missed in frame 2
    assemblies["single"] = {i: np.array([[5.0, 6.0, 0.9]]) for i in range(4)}
    tracklets = build_tracklets(
        assemblies_data=assemblies,
        track_method="box",
        inference_cfg={"max_age": 5, "min_hits": 1, "topktoretain": 2, "pcutoff": 0.5, "boundingboxslack": 0},
        joints=["nose", "ear", "led"],
        scorer="DLC",
        num_frames=4,
        unique_bodyparts=["led"],
    )

    manager = _load(tmp_path, tracklets, auto_fill)

    assert manager.nframes == 4
    nan = np.nan
    for expected in ([10] * 4, [11] * 4, [100, 100, nan, 100], [101, 101, nan, 101], [5] * 4):
        assert any(np.array_equal(row, expected, equal_nan=True) for row in manager.xy[:, :, 0])
    assert any(np.array_equal(row, [0.8] * 4) for row in manager.prob.astype(float).round(3))


@pytest.mark.parametrize("auto_fill", [True, False])
def test_load_tracklets_with_flat_rows_of_the_bodyparts(tmp_path, auto_fill):
    """The skeleton tracker stores its own predictions as flat rows of x, y and
    likelihood of the bodyparts, among `(n_bodyparts, 4)` poses (synthetic data)."""
    predicted = np.array([20.0, 20.0, 1.0, 21.0, 21.0, 1.0])
    tracklets = {"header": HEADER, 0: {"frame0": _animal(10.0), "frame1": predicted, "frame2": _animal(30.0)}}

    manager = _load(tmp_path, tracklets, auto_fill)

    assert any(np.array_equal(row, [10, 20, 30]) for row in manager.xy[:, :, 0])
    assert any(np.array_equal(row, [11, 21, 31]) for row in manager.xy[:, :, 1])


@pytest.mark.parametrize("auto_fill", [True, False])
def test_load_tracklets_with_unique_bodyparts_first_in_header(tmp_path, auto_fill):
    """Poses are placed by the header columns of their bodyparts, wherever the unique
    bodyparts are in the header (synthetic data)."""
    header = pd.MultiIndex.from_product(
        [["DLC"], ["led", "nose", "ear"], ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"]
    )
    tracklets = {
        "header": header,
        0: {f"frame{i}": _animal(10.0) for i in range(3)},
        "single": {i: np.array([[5.0, 6.0, 0.9]]) for i in range(3)},
    }

    manager = _load(tmp_path, tracklets, auto_fill)

    for expected in ([10] * 3, [11] * 3, [5] * 3):
        assert any(np.array_equal(row, expected) for row in manager.xy[:, :, 0])
