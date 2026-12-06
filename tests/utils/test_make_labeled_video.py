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
"""Tests for deeplabcut.utils.make_labeled_video."""

import pickle
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pytest

from deeplabcut.core.frame_keys import frame_key, frame_key_width
from deeplabcut.utils import make_labeled_video
from deeplabcut.utils.make_labeled_video import _get_default_conf_to_alpha


class _FakeVideo:
    """Video whose frame count (as reported by OpenCV) is 1001."""

    fps = 30
    dimensions = (8, 6)

    def __init__(self, video_path):
        self._index = 0

    def __len__(self):
        return 1001

    def set_to_frame(self, index):
        self._index = index

    def read_frame(self):
        if self._index in (5, 999):
            return np.zeros((6, 8, 3), dtype=np.uint8)
        return None


def test_create_video_from_pickled_tracks_reads_keys_of_any_width(tmp_path, monkeypatch):
    """Tracks keyed for 1000 predicted frames are drawn on a video OpenCV reports as
    having 1001 frames, i.e. with a key width that differs from the video's. Integer
    keys (as in the "single" track of unique bodyparts) are frame indices, and keys
    that are not frame keys are ignored."""
    width = frame_key_width(1000)
    pose = np.array([[1.0, 2.0, 0.9], [3.0, 4.0, 0.9]])  # synthetic keypoints
    track = {frame_key(5, width): pose, frame_key(999, width): pose + 1, "frame999.png": pose + 2}
    tracks = {"header": None, 0: track, "single": {5: pose[:1] + 10}}
    pickle_file = tmp_path / "tracks.pickle"
    with pickle_file.open("wb") as f:
        pickle.dump(tracks, f)

    drawn = {}

    def savefig(image_output):
        lines = plt.gca().lines[:2]  # one marker line per track, in the order of `tracks`
        drawn[image_output.rsplit("frame", 1)[-1]] = [tuple(list(v) for v in line.get_data()) for line in lines]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(make_labeled_video, "VideoWriter", _FakeVideo)
    monkeypatch.setattr(plt, "savefig", savefig)
    monkeypatch.setattr(subprocess, "call", lambda *args, **kwargs: 0)

    make_labeled_video.create_video_from_pickled_tracks(
        "video.mp4", str(pickle_file), destfolder=str(tmp_path / "frames"), output_name="tracks.mp4"
    )
    plt.close("all")

    assert drawn == {
        "0005.png": [([1.0, 3.0], [2.0, 4.0]), ([11.0], [12.0])],
        "0999.png": [([2.0, 4.0], [3.0, 5.0]), ([], [])],
    }


def test_default_conf_to_alpha_disabled():
    assert _get_default_conf_to_alpha(False, 0.6) is None


@pytest.mark.parametrize(
    "pcutoff, confidence, expected",
    [
        (0.6, [0.0, 0.6, 0.8, 1.0], [0.0, 0.0, 0.5, 1.0]),
        (0.0, [0.0, 0.25, 1.0], [0.0, 0.25, 1.0]),
    ],
)
def test_default_conf_to_alpha_survives_pickling(pcutoff, confidence, expected):
    # create_labeled_video sends the function to worker processes
    conf_to_alpha = _get_default_conf_to_alpha(True, pcutoff)
    restored = pickle.loads(pickle.dumps(conf_to_alpha))
    for fn in (conf_to_alpha, restored):
        np.testing.assert_allclose(fn(np.array(confidence)), expected)
