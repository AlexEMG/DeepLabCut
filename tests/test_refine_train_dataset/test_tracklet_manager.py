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
