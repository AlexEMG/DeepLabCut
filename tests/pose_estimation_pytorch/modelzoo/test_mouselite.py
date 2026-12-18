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
"""Tests for MouseLite as a SuperAnimal-TopViewMouse pose model.

Only the last test needs the optional ``mouselite`` package, and the conversion
tests need ``supervision`` (a ``mouselite`` dependency); the others use synthetic
predictions and a synthetic video.
"""

import pathlib
import socket
import sys
import types

import cv2
import numpy as np
import pandas as pd
import pytest

from deeplabcut.modelzoo.utils import get_super_animal_project_cfg, get_super_animal_scorer
from deeplabcut.modelzoo.video_inference import video_inference_superanimal
from deeplabcut.pose_estimation_pytorch.modelzoo.inference import _video_inference_superanimal
from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite import (
    MOUSELITE_MODEL_NAME,
    MOUSELITE_SUPERANIMAL,
    MouseLiteInferenceRunner,
    keypoints_to_prediction,
)
from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite import inference as ml_inference

NUM_BODYPARTS = 27


def _keypoints(xy, keypoint_confidence, xyxy, detection_confidence):
    """Synthetic RF-DETR-style keypoints, with the model's boxes in ``data["xyxy"]``."""
    sv = pytest.importorskip("supervision", reason="supervision not installed")
    return sv.KeyPoints(
        xy=np.asarray(xy, dtype=np.float32),
        keypoint_confidence=np.asarray(keypoint_confidence, dtype=np.float32),
        detection_confidence=np.asarray(detection_confidence, dtype=np.float32),
        data={"xyxy": np.asarray(xyxy, dtype=np.float32)},
    )


@pytest.mark.unittest
def test_keypoints_to_prediction_sorts_pads_and_converts_boxes():
    # Synthetic detections: 3 animals, the most confident one second.
    xy = np.arange(3 * NUM_BODYPARTS * 2, dtype=float).reshape(3, NUM_BODYPARTS, 2)
    keypoints = _keypoints(
        xy,
        np.full((3, NUM_BODYPARTS), 0.5),
        [[0, 0, 10, 20], [5, 5, 25, 15], [1, 2, 3, 4]],
        [0.6, 0.9, 0.7],
    )

    prediction = keypoints_to_prediction(keypoints, max_individuals=4)

    assert prediction["bodyparts"].shape == (4, NUM_BODYPARTS, 3)
    np.testing.assert_array_equal(prediction["bodyparts"][0, :, :2], xy[1])
    np.testing.assert_array_equal(prediction["bodyparts"][1, :, :2], xy[2])
    np.testing.assert_array_equal(prediction["bodyparts"][:3, :, 2], 0.5)
    np.testing.assert_array_equal(prediction["bodyparts"][3], -1)
    np.testing.assert_array_equal(prediction["bboxes"][0], [5, 5, 20, 10])  # xywh
    np.testing.assert_allclose(prediction["bbox_scores"], [0.9, 0.7, 0.6])


@pytest.mark.unittest
def test_keypoints_to_prediction_keeps_the_most_confident():
    xy = np.zeros((3, NUM_BODYPARTS, 2))
    xy[:, :, 0] = np.array([1, 2, 3])[:, None]
    keypoints = _keypoints(xy, np.ones((3, NUM_BODYPARTS)), np.zeros((3, 4)), [0.2, 0.9, 0.5])
    prediction = keypoints_to_prediction(keypoints, max_individuals=2)
    np.testing.assert_array_equal(prediction["bodyparts"][:, 0, 0], [2, 3])
    assert len(prediction["bboxes"]) == 2


@pytest.mark.unittest
def test_keypoints_to_prediction_without_detections():
    keypoints = _keypoints(np.zeros((0, NUM_BODYPARTS, 2)), np.zeros((0, NUM_BODYPARTS)), np.zeros((0, 4)), np.zeros(0))
    prediction = keypoints_to_prediction(keypoints, max_individuals=2)
    np.testing.assert_array_equal(prediction["bodyparts"], -1)
    assert prediction["bboxes"].shape == (0, 4)


@pytest.mark.unittest
def test_model_cfg_uses_topviewmouse_bodyparts():
    model_cfg = ml_inference.build_mouselite_model_cfg(max_individuals=2)
    expected = get_super_animal_project_cfg(MOUSELITE_SUPERANIMAL)["bodyparts"]
    assert model_cfg["metadata"]["bodyparts"] == expected
    assert len(expected) == NUM_BODYPARTS
    assert model_cfg["metadata"]["individuals"] == ["animal0", "animal1"]


@pytest.mark.unittest
@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"superanimal_name": "superanimal_quadruped"}, ValueError),
        ({"video_adapt": True}, NotImplementedError),
    ],
)
def test_unsupported_options_raise_before_loading_the_model(kwargs, error):
    kwargs = {"superanimal_name": MOUSELITE_SUPERANIMAL, **kwargs}
    with pytest.raises(error):
        ml_inference._video_inference_mouselite("video.mp4", max_individuals=1, pcutoff=0.1, **kwargs)


@pytest.mark.unittest
@pytest.mark.parametrize(
    "checkpoint, scorer",
    [
        (None, "superanimal_topviewmouse_mouselite"),
        ("runs/checkpoint_best_total.pth", "superanimal_topviewmouse_mouselite_checkpoint_best_total"),
        ("ckpt.v2.pth", "superanimal_topviewmouse_mouselite_ckpt.v2"),
    ],
)
def test_scorer_names_mouselite_and_the_custom_checkpoint(checkpoint, scorer):
    model_path = ml_inference.mouselite_scorer_path(checkpoint)
    assert get_super_animal_scorer(MOUSELITE_SUPERANIMAL, model_path, None) == scorer


@pytest.mark.unittest
def test_video_inference_superanimal_routes_mouselite_without_a_detector(monkeypatch):
    calls = []
    monkeypatch.setattr(ml_inference, "_video_inference_mouselite", lambda *a, **kw: calls.append((a, kw)) or {})

    video_inference_superanimal(["video.mp4"], MOUSELITE_SUPERANIMAL, model_name=MOUSELITE_MODEL_NAME)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (["video.mp4"], MOUSELITE_SUPERANIMAL)
    assert kwargs["detector_name"] is None
    assert kwargs["device"] == "auto"


@pytest.mark.unittest
def test_runner_forwards_device_to_mouselite(monkeypatch):
    calls = []
    models = types.ModuleType("mouselite.models")
    models.get_model = lambda *a, **kw: calls.append(kw)
    monkeypatch.setitem(sys.modules, "mouselite", types.ModuleType("mouselite"))
    monkeypatch.setitem(sys.modules, "mouselite.models", models)

    MouseLiteInferenceRunner(max_individuals=1, device="cuda:0")

    assert calls[0]["device"] == "cuda:0"


class _StandInRunner:
    """Returns the same synthetic pose for every frame, like a MouseLite runner."""

    batch_size = 1

    def __init__(self, prediction):
        self.prediction = prediction

    def inference(self, images, shelf_writer=None):
        return [dict(self.prediction) for _ in images]


@pytest.fixture
def synthetic_video(tmp_path) -> pathlib.Path:
    """A 5-frame, 64x48 black video (synthetic test data)."""
    path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


@pytest.mark.unittest
def test_superanimal_video_loop_uses_a_given_pose_runner(synthetic_video, tmp_path):
    model_cfg = ml_inference.build_mouselite_model_cfg(max_individuals=1)
    bodyparts = np.full((1, NUM_BODYPARTS, 3), 7.0)
    bodyparts[..., 2] = 0.8
    prediction = {"bodyparts": bodyparts, "bboxes": np.array([[1.0, 2.0, 10.0, 20.0]]), "bbox_scores": np.array([0.9])}

    results = _video_inference_superanimal(
        [str(synthetic_video)],
        MOUSELITE_SUPERANIMAL,
        model_cfg=model_cfg,
        model_snapshot_path=MOUSELITE_MODEL_NAME,
        detector_snapshot_path=None,
        max_individuals=1,
        pcutoff=0.5,
        dest_folder=tmp_path,
        create_labeled_video=False,
        pose_runner=_StandInRunner(prediction),
    )

    output = tmp_path / "synthetic_superanimal_topviewmouse_mouselite.h5"
    assert output.exists()
    df = pd.read_hdf(output)
    pd.testing.assert_frame_equal(df, results[str(synthetic_video)])
    assert len(df) == 5
    assert df.columns.get_level_values("bodyparts").unique().tolist() == model_cfg["metadata"]["bodyparts"]
    np.testing.assert_array_equal(df.xs("likelihood", level="coords", axis=1).to_numpy(), 0.8)
    np.testing.assert_array_equal(df.xs("x", level="coords", axis=1).to_numpy(), 7.0)


def _has_network(host="huggingface.co", port=443, timeout=3) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


_OPENFIELD_VIDEO = (
    pathlib.Path(__file__).resolve().parents[3] / "examples" / "openfield-Pranav-2018-10-30" / "videos" / "m3v1mp4.mp4"
)


@pytest.mark.mouselite
@pytest.mark.functional
@pytest.mark.skipif(not _has_network(), reason="No network connection (needed to download model weights)")
def test_mouselite_runner_on_openfield_frames():
    pytest.importorskip("mouselite", reason="mouselite not installed")
    from deeplabcut.pose_estimation_pytorch.apis.videos import VideoIterator

    runner = MouseLiteInferenceRunner(max_individuals=2, batch_size=2, num_bodyparts=NUM_BODYPARTS)
    video = VideoIterator(_OPENFIELD_VIDEO)
    frames = [next(video) for _ in range(3)]  # an odd count, so the last batch is partial

    predictions = runner.inference(frames)

    assert len(predictions) == 3
    for prediction in predictions:
        assert prediction["bodyparts"].shape == (2, NUM_BODYPARTS, 3)
        # The example video shows a single mouse.
        assert len(prediction["bboxes"]) == 1
        assert prediction["bbox_scores"][0] > 0.5
        np.testing.assert_array_equal(prediction["bodyparts"][1], -1)
