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
"""Tests for the frame-key helpers in deeplabcut.core.frame_keys."""

import numpy as np
import pytest

from deeplabcut.core.frame_keys import (
    frame_index,
    frame_key,
    frame_key_width,
    read_frame_key_width,
)


@pytest.mark.parametrize("num_frames", [1, 9, 10, 11, 99, 100, 101, 999, 1000, 1001, 100_000])
def test_frame_index_inverts_frame_key(num_frames):
    width = frame_key_width(num_frames)
    for index in {0, 1, num_frames - 1, num_frames, 10 * num_frames}:
        assert frame_index(frame_key(index, width)) == index


@pytest.mark.parametrize(
    "key,index",
    [
        # The index does not depend on the width the key was written with, e.g. when
        # the frame count used by the writer and the reader differ by one around a
        # power of ten
        ("frame000", 0),
        ("frame0000", 0),
        ("frame999", 999),
        ("frame1000", 1000),
    ],
)
def test_frame_index_ignores_width(key, index):
    assert frame_index(key) == index


@pytest.mark.parametrize(
    "key",
    ["metadata", "frame", "frame-1", "frame_001", "frame001.png", "img001", "Frame001", "frame1a", "frame\u0661"],
)
def test_frame_index_rejects_malformed_keys(key):
    with pytest.raises(ValueError, match="not a frame key"):
        frame_index(key)
    assert frame_index(key, strict=False) is None


@pytest.mark.parametrize("key", [0, 7, np.int64(42)])
def test_frame_index_accepts_integer_keys(key):
    # e.g. the "single" track of unique bodyparts in tracklet pickles
    assert frame_index(key) == int(key)
    assert frame_index(key, strict=False) == int(key)


@pytest.mark.parametrize(
    "data,width",
    [
        ({"metadata": {}, "frame007": {}}, 3),
        ({"metadata": {"key_str_width": None}, "frame7": {}}, 1),
        ({"metadata": {}}, 1),
        # TensorFlow feature shelves have frame keys but no metadata entry
        ({"frame07": {}, "frame08": {}}, 2),
        # zfill does not truncate, so later frames can have longer keys
        ({"frame100": {}, "frame99": {}}, 2),
        # only full frame keys count, not other keys that start with "frame"
        ({"frames": {}, "frame007": {}}, 3),
    ],
)
def test_read_frame_key_width_without_stored_width(data, width):
    assert read_frame_key_width(data) == width
