from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from deeplabcut.core import trackingutils
from deeplabcut.pose_estimation_pytorch.apis.tracklets import build_tracklets
from deeplabcut.refine_training_dataset.stitch import TrackletStitcher


@pytest.mark.parametrize(
    "assemblies_data, inference_cfg, joints, scorer, num_frames, unique_bodyparts",
    [
        (
            # assemblies_data
            {
                "single": {
                    0: np.array([[1, 2, 0.9]]),
                    1: np.array([[1, 3, 0.7]]),
                    2: np.array([[0, 1, 0.9]]),
                },
                0: [
                    np.array([[10, 20, 0.9, -1], [30, 40, 0.8, -1]]),
                    np.array([[13, 23, 0.9, -1], [33, 43, 0.8, -1]]),
                ],
                1: [
                    np.array([[9, 19, 0.9, -1], [29, 41, 0.8, -1]]),
                    np.array([[15, 21, 0.9, -1], [35, 45, 0.8, -1]]),
                ],
                2: [
                    np.array([[13, 23, 0.9, -1], [33, 43, 0.8, -1]]),
                    np.array([[10, 20, 0.9, -1], [30, 40, 0.8, -1]]),
                ],
            },
            # inference_cfg
            {"max_age": 3, "min_hits": 1, "topktoretain": 1, "pcutoff": 0.5},
            # joints
            ["nose", "ear"],
            # scorer
            "DLC",
            # num_frames
            3,
            # unique_bodyparts
            ["led"],
        ),
        (
            # assemblies_data
            {
                0: [
                    np.array([[10, 20, 0.9, -1], [30, 40, 0.8, -1]]),
                    np.array([[13, 23, 0.9, -1], [33, 43, 0.8, -1]]),
                ],
                1: [
                    np.array([[9, 19, 0.9, -1], [29, 41, 0.8, -1]]),
                    np.array([[15, 21, 0.9, -1], [35, 45, 0.8, -1]]),
                ],
                2: [
                    np.array([[13, 23, 0.9, -1], [33, 43, 0.8, -1]]),
                    np.array([[10, 20, 0.9, -1], [30, 40, 0.8, -1]]),
                ],
            },
            # inference_cfg
            {"max_age": 3, "min_hits": 1, "topktoretain": 1, "pcutoff": 0.5},
            # joints
            ["nose", "ear"],
            # scorer
            "DLC",
            # num_frames
            3,
            # unique_bodyparts
            None,
        ),
    ],
)
def test_build_tracklets(
    assemblies_data: dict,
    inference_cfg: dict,
    joints: list,
    scorer: str,
    num_frames: int,
    unique_bodyparts: list,
):
    # Run the function
    tracklets = build_tracklets(
        assemblies_data=assemblies_data,
        track_method="box",
        inference_cfg=inference_cfg,
        joints=joints,
        scorer=scorer,
        num_frames=num_frames,
        unique_bodyparts=unique_bodyparts,
        identity_only=False,
    )

    # # Assertions
    assert "header" in tracklets
    assert isinstance(tracklets["header"], pd.MultiIndex)
    if unique_bodyparts:
        assert "single" in tracklets
    else:
        assert "single" not in tracklets

    assert isinstance(tracklets, dict)


TRACKING_CFG = {"max_age": 1, "min_hits": 1, "topktoretain": 2, "pcutoff": 0.5, "boundingboxslack": 0}


def _synthetic_assemblies(num_bodyparts: int, num_frames: int = 3) -> dict:
    """Synthetic assemblies for two animals; each keypoint's x is its bodypart index."""

    def animal(offset: int) -> np.ndarray:
        pose = np.zeros((num_bodyparts, 4))
        pose[:, 0] = np.arange(num_bodyparts) + offset
        pose[:, 1] = offset
        pose[:, 2] = 0.9
        pose[:, 3] = -1
        return pose

    return {"single": {}, **{i: [animal(0), animal(100)] for i in range(num_frames)}}


@pytest.mark.parametrize("unique_bodyparts", [None, ["led"]])
def test_build_tracklets_tracks_the_bodyparts_that_are_not_ignored(unique_bodyparts):
    multi_bodyparts = ["nose", "ear_l", "ear_r", "neck", "back", "hip", "tail_base", "tail_tip"]
    joints = multi_bodyparts + (unique_bodyparts or [])
    tracked = []
    original_track = trackingutils.SORTEllipse.track

    def track(self, xy):
        tracked.append(xy)
        return original_track(self, xy)

    with patch.object(trackingutils.SORTEllipse, "track", track):
        build_tracklets(
            assemblies_data=_synthetic_assemblies(len(multi_bodyparts)),
            track_method="ellipse",
            inference_cfg=TRACKING_CFG,
            joints=joints,
            scorer="DLC",
            num_frames=3,
            ignore_bodyparts=["ear_r", "tail_base"],
            unique_bodyparts=unique_bodyparts,
        )

    assert len(tracked) == 3
    for xy in tracked:
        np.testing.assert_array_equal(xy[0, :, 0], [0, 1, 3, 4, 5, 7])


@pytest.mark.parametrize(
    "ignore_bodyparts, unique_bodyparts",
    [(["tail"], None), (None, ["led"]), (["tail"], ["led"])],
)
def test_build_tracklets_skeleton_with_ignored_or_unique_bodyparts(ignore_bodyparts, unique_bodyparts):
    multi_bodyparts = ["nose", "ear", "neck", "tail"]
    tracklets = build_tracklets(
        assemblies_data=_synthetic_assemblies(len(multi_bodyparts)),
        track_method="skeleton",
        inference_cfg=TRACKING_CFG,
        joints=multi_bodyparts + (unique_bodyparts or []),
        scorer="DLC",
        num_frames=3,
        ignore_bodyparts=ignore_bodyparts,
        unique_bodyparts=unique_bodyparts,
    )

    tracks = [key for key in tracklets if key not in ("header", "single")]
    assert len(tracks) == 2


def test_build_tracklets_warns_about_unknown_ignored_bodyparts():
    with pytest.warns(UserWarning, match="unknown bodyparts"):
        build_tracklets(
            assemblies_data=_synthetic_assemblies(2),
            track_method="ellipse",
            inference_cfg=TRACKING_CFG,
            joints=["nose", "ear"],
            scorer="DLC",
            num_frames=3,
            ignore_bodyparts=["tail"],
        )


def test_build_tracklets_rejects_ignoring_every_bodypart():
    with pytest.raises(ValueError, match="nothing is left to track"):
        build_tracklets(
            assemblies_data=_synthetic_assemblies(2),
            track_method="ellipse",
            inference_cfg=TRACKING_CFG,
            joints=["nose", "ear"],
            scorer="DLC",
            num_frames=3,
            ignore_bodyparts=["nose", "ear"],
        )


@pytest.mark.parametrize("topktoretain, identity_only", [(1, False), (2, True)])
def test_build_tracklets_allows_ignoring_every_bodypart_without_geometric_tracking(topktoretain, identity_only):
    tracklets = build_tracklets(
        assemblies_data=_synthetic_assemblies(2),
        track_method="ellipse",
        inference_cfg={**TRACKING_CFG, "topktoretain": topktoretain},
        joints=["nose", "ear"],
        scorer="DLC",
        num_frames=3,
        ignore_bodyparts=["nose", "ear"],
        identity_only=identity_only,
    )

    assert "header" in tracklets


@pytest.mark.parametrize("ignore_bodyparts", [None, ["d"]])
def test_build_tracklets_stores_skeleton_predictions_like_assemblies(ignore_bodyparts):
    """Frames where a skeleton tracker matched no animal hold its prediction in the
    layout of the assemblies, so the tracklets can be stitched."""
    assemblies = _synthetic_assemblies(4, num_frames=4)
    assemblies[2] = assemblies[2][:1]  # the second animal is missed in frame 2
    tracklets = build_tracklets(
        assemblies_data=assemblies,
        track_method="skeleton",
        inference_cfg={**TRACKING_CFG, "max_age": 5},
        joints=["a", "b", "c", "d"],
        scorer="DLC",
        num_frames=4,
        ignore_bodyparts=ignore_bodyparts,
    )

    poses = [pose for key, track in tracklets.items() if key not in ("header", "single") for pose in track.values()]
    assert {np.shape(pose) for pose in poses} == {(4, 4)}
    predicted = [pose for pose in poses if np.nanmax(pose[:, 2]) == 1]  # assemblies have a score of 0.9
    assert len(predicted) == 1
    tracked = [0, 1, 2] if ignore_bodyparts else [0, 1, 2, 3]
    np.testing.assert_array_equal(predicted[0][tracked, 2], 1)
    assert np.isnan(predicted[0][:, 3]).all()
    assert np.isfinite(predicted[0][tracked, :2]).all()
    if ignore_bodyparts:
        assert np.isnan(predicted[0][3, :3]).all()

    TrackletStitcher.from_dict_of_dict(dict(tracklets), n_tracks=2, min_length=3)
