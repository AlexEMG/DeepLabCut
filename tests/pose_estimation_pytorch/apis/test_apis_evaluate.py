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
from dataclasses import dataclass
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

import deeplabcut.pose_estimation_pytorch.apis as apis
import deeplabcut.pose_estimation_pytorch.data as data

PREDICT = Mock()


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize("num_individuals", [1, 2, 5])
@pytest.mark.parametrize(
    "bodyparts, error",
    [
        (["nose", "left_ear"], [5, 10]),
        (["nose", "left_ear", "right_ear"], [2, 3, 4]),
    ],
)
def test_evaluate_basic(
    num_individuals: int,
    bodyparts: list[str],
    error: list[float],
) -> None:
    print()
    gt, pred = generate_data(1, num_individuals, len(bodyparts), error)

    pose_runner = Mock()

    PREDICT.return_value = {img: {"bodyparts": pose} for img, pose in pred.items()}
    loader = build_mock_loader(gt, num_individuals, bodyparts)
    results, preds = apis.evaluate(pose_runner, loader, mode="test")
    print("results", results)
    np.testing.assert_almost_equal(results["rmse"], np.mean(error))


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize("num_individuals", [1, 2, 5])
@pytest.mark.parametrize(
    "bodyparts, error",
    [
        (["nose", "left_ear"], [5, 10]),
        (["nose", "left_ear", "right_ear"], [2, 3, 4]),
    ],
)
@pytest.mark.parametrize(
    "unique_bodyparts, unique_error",
    [
        (["top_left"], [2]),
        (["top_left", "bottom_right"], [2, 3]),
    ],
)
def test_evaluate_with_unique_bodyparts(
    num_individuals: int,
    bodyparts: list[str],
    error: list[float],
    unique_bodyparts: list[str],
    unique_error: list[float],
) -> None:
    print()
    num_images = 5
    gt, pred = generate_data(num_images, num_individuals, len(bodyparts), error)
    gt_unique, pred_unique = generate_data(num_images, 1, len(unique_bodyparts), unique_error)

    pose_runner = Mock()
    PREDICT.return_value = {
        img: {"bodyparts": pose, "unique_bodyparts": pred_unique[img]} for img, pose in pred.items()
    }
    loader = build_mock_loader(gt, num_individuals, bodyparts, gt_unique=gt_unique, unique=unique_bodyparts)
    results, preds = apis.evaluate(pose_runner, loader, mode="test")
    idv_errors = np.tile(error, (num_individuals, 1)).reshape(-1)
    expected_rmse = np.mean(np.concatenate([idv_errors, unique_error]))
    print(num_individuals)
    print(error)
    print(idv_errors)
    print(unique_error)
    print(np.concatenate([idv_errors, unique_error]))
    print(expected_rmse)
    print("results", results)
    np.testing.assert_almost_equal(results["rmse"], expected_rmse)


@dataclass
class CompTestConfig:
    num_individuals: int = 1
    bodyparts: tuple[str, ...] = ("nose", "left_ear")
    error: tuple[float, ...] = (5, 10)
    unique_bodyparts: tuple[str, ...] = ("top_left",)
    unique_error: tuple[float, ...] = (2,)
    comparison_bodyparts: str | list[str] | None = None
    expected_error: float = (2 + 5 + 10) / 3

    def num_bpt(self) -> int:
        return len(self.bodyparts)

    def num_unique(self) -> int:
        return len(self.unique_bodyparts)


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize(
    "cfg",
    [
        CompTestConfig(comparison_bodyparts=None),
        CompTestConfig(comparison_bodyparts="all"),
        CompTestConfig(comparison_bodyparts=["nose", "left_ear", "top_left"]),
        CompTestConfig(num_individuals=2, expected_error=(2 + 5 + 5 + 10 + 10) / 5),
        CompTestConfig(comparison_bodyparts="nose", expected_error=5),
        CompTestConfig(comparison_bodyparts=["nose"], expected_error=5),
        CompTestConfig(comparison_bodyparts=["left_ear"], expected_error=10),
        CompTestConfig(comparison_bodyparts=["nose", "left_ear"], expected_error=7.5),
        CompTestConfig(comparison_bodyparts="top_left", expected_error=2),
        CompTestConfig(comparison_bodyparts=["top_left"], expected_error=2),
        CompTestConfig(
            unique_bodyparts=("a", "b", "c"),
            unique_error=(3.0, 4.0, 5.0),
            comparison_bodyparts=["a", "b", "c"],
            expected_error=4,
        ),
        CompTestConfig(
            num_individuals=1,
            unique_bodyparts=("a", "b", "c"),
            unique_error=(3.0, 4.0, 5.0),
            comparison_bodyparts=["nose", "a", "b", "c"],
            expected_error=(5.0 + 3.0 + 4.0 + 5.0) / 4,
        ),
        CompTestConfig(
            num_individuals=7,
            unique_bodyparts=("a", "b", "c"),
            unique_error=(3.0, 4.0, 5.0),
            comparison_bodyparts=["nose", "left_ear", "a", "b"],
            expected_error=((7 * 5) + (7 * 10) + 3.0 + 4.0) / (7 + 7 + 2),
        ),
    ],
)
def test_evaluate_with_comparison_bodyparts(cfg: CompTestConfig) -> None:
    print()
    num_images = 5
    gt, pred = generate_data(num_images, cfg.num_individuals, cfg.num_bpt(), cfg.error)
    gt_unique, pred_unique = generate_data(num_images, 1, cfg.num_unique(), cfg.unique_error)

    pose_runner = Mock()
    PREDICT.return_value = {
        img: {"bodyparts": pose, "unique_bodyparts": pred_unique[img]} for img, pose in pred.items()
    }
    loader = build_mock_loader(
        gt,
        cfg.num_individuals,
        cfg.bodyparts,
        gt_unique=gt_unique,
        unique=cfg.unique_bodyparts,
    )
    results, preds = apis.evaluate(
        pose_runner,
        loader,
        mode="test",
        comparison_bodyparts=cfg.comparison_bodyparts,
    )
    print(cfg)
    print("results", results)
    np.testing.assert_almost_equal(results["rmse"], cfg.expected_error)


@dataclass
class KeypointData:
    img: int
    idv: int
    bodypart: str
    gt: tuple[float, float]
    pred: tuple[float, float]
    score: float

    def image(self) -> str:
        return f"image_{self.img:04d}.png"

    def error(self) -> float:
        return np.linalg.norm(np.asarray(self.gt, dtype=float) - np.asarray(self.pred, dtype=float)).item()


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize(
    "pcutoff",
    [0.4, 0.6, 0.8, [0.3, 0.5, 0.7]],
)
@pytest.mark.parametrize(
    "keypoints",
    [
        [
            KeypointData(img=0, idv=0, bodypart="a", gt=(10, 10), pred=(11, 10), score=0.7),
            KeypointData(img=0, idv=0, bodypart="b", gt=(20, 20), pred=(21, 20), score=0.7),
            KeypointData(img=0, idv=0, bodypart="c", gt=(20, 20), pred=(20, 22), score=0.5),
        ],
        [
            KeypointData(img=0, idv=0, bodypart="a", gt=(10, 10), pred=(11, 10), score=0.7),
            KeypointData(img=0, idv=0, bodypart="b", gt=(20, 20), pred=(21, 20), score=0.5),
            KeypointData(img=0, idv=0, bodypart="c", gt=(30, 30), pred=(30, 32), score=0.2),
            KeypointData(img=0, idv=1, bodypart="a", gt=(40, 10), pred=(41, 10), score=0.7),
            KeypointData(img=0, idv=1, bodypart="b", gt=(50, 20), pred=(49, 20), score=0.5),
            KeypointData(img=0, idv=1, bodypart="c", gt=(60, 20), pred=(58, 20), score=0.2),
        ],
    ],
)
def test_evaluate_with_pcutoff(
    pcutoff: float | list[float],
    keypoints: list[KeypointData],
) -> None:
    print()

    images = {d.image() for d in keypoints}
    individuals = list({d.idv for d in keypoints if d.idv != -1})
    bodyparts = list({d.bodypart for d in keypoints if d.idv != -1})
    unique_bodyparts = list({d.bodypart for d in keypoints if d.idv == -1})

    num_idv = len(individuals)
    num_bodyparts = len(bodyparts)
    len(unique_bodyparts)

    gt, pred = {}, {}
    for img in images:
        gt[img] = np.zeros((num_idv, num_bodyparts, 3))
        pred[img] = np.zeros((num_idv, num_bodyparts, 3))

    errors = []
    errors_cutoff = []
    for kpt in keypoints:
        img = kpt.image()
        bpt = bodyparts.index(kpt.bodypart)

        gt[img][kpt.idv, bpt, :2] = kpt.gt
        gt[img][kpt.idv, bpt, 2] = 2
        pred[img][kpt.idv, bpt, :2] = kpt.pred
        pred[img][kpt.idv, bpt, 2] = kpt.score

        if isinstance(pcutoff, list):
            bpt_cutoff = pcutoff[bpt]
        else:
            bpt_cutoff = pcutoff

        errors.append(kpt.error())
        if kpt.score >= bpt_cutoff:
            errors_cutoff.append(kpt.error())

    print(errors)
    print(errors_cutoff)

    pose_runner = Mock()
    PREDICT.return_value = {img: {"bodyparts": pose} for img, pose in pred.items()}
    loader = build_mock_loader(gt, num_idv, bodyparts)
    results, preds = apis.evaluate(pose_runner, loader, mode="test", pcutoff=pcutoff)
    print("results", results)
    np.testing.assert_almost_equal(results["rmse"], np.mean(errors))
    np.testing.assert_almost_equal(results["rmse_pcutoff"], np.mean(errors_cutoff))
    if "rmse_detections" in results:
        np.testing.assert_almost_equal(results["rmse_detections"], np.mean(errors))
        np.testing.assert_almost_equal(results["rmse_detections_pcutoff"], np.mean(errors_cutoff))


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize(
    "pcutoff",
    [
        0.4,
        0.6,
        0.8,
        [0.3, 0.5, 0.7, 0.4, 0.6],
        [0.25, 0.43, 0.61, 0.46, 0.92],
        [0.12, 0.15, 0.92, 0.97, 0.85],
        [0.92, 0.97, 0.85, 0.12, 0.15],
    ],
)
@pytest.mark.parametrize(
    "keypoints",
    [
        [
            KeypointData(img=0, idv=0, bodypart="a", gt=(10, 10), pred=(11, 10), score=0.7),
            KeypointData(img=0, idv=0, bodypart="b", gt=(20, 20), pred=(21, 20), score=0.7),
            KeypointData(img=0, idv=0, bodypart="c", gt=(20, 20), pred=(20, 22), score=0.5),
            KeypointData(img=0, idv=-1, bodypart="u1", gt=(20, 20), pred=(20, 22), score=0.5),
            KeypointData(img=0, idv=-1, bodypart="u2", gt=(20, 20), pred=(20, 22), score=0.3),
        ],
        [
            KeypointData(img=0, idv=0, bodypart="a", gt=(10, 10), pred=(11, 10), score=0.7),
            KeypointData(img=0, idv=0, bodypart="b", gt=(20, 20), pred=(21, 20), score=0.5),
            KeypointData(img=0, idv=0, bodypart="c", gt=(30, 30), pred=(30, 32), score=0.2),
            KeypointData(img=0, idv=1, bodypart="a", gt=(40, 10), pred=(41, 10), score=0.7),
            KeypointData(img=0, idv=1, bodypart="b", gt=(50, 20), pred=(49, 20), score=0.5),
            KeypointData(img=0, idv=1, bodypart="c", gt=(60, 20), pred=(58, 20), score=0.2),
            KeypointData(img=0, idv=-1, bodypart="u1", gt=(2, 3), pred=(3, 3), score=0.7),
            KeypointData(img=0, idv=-1, bodypart="u2", gt=(20, 20), pred=(20, 22), score=0.9),
        ],
        [
            KeypointData(img=0, idv=0, bodypart="a", gt=(8, 13), pred=(11, 10), score=0.7),
            KeypointData(img=0, idv=0, bodypart="b", gt=(20, 27), pred=(21, 20), score=0.5),
            KeypointData(img=0, idv=0, bodypart="c", gt=(30, 36), pred=(30, 32), score=0.2),
            KeypointData(img=0, idv=-1, bodypart="u1", gt=(2, 3), pred=(3, 3), score=0.7),
            KeypointData(img=0, idv=-1, bodypart="u2", gt=(20, 20), pred=(20, 22), score=0.9),
            KeypointData(img=1, idv=0, bodypart="a", gt=(15, 20), pred=(41, 10), score=0.7),
            KeypointData(img=1, idv=0, bodypart="b", gt=(20, 12), pred=(49, 20), score=0.5),
            KeypointData(img=1, idv=0, bodypart="c", gt=(17, 32), pred=(58, 20), score=0.2),
            KeypointData(img=1, idv=-1, bodypart="u1", gt=(37, 4), pred=(3, 3), score=0.7),
            KeypointData(img=1, idv=-1, bodypart="u2", gt=(12, 6), pred=(20, 22), score=0.9),
        ],
        [
            KeypointData(img=0, idv=0, bodypart="a", gt=(8, 13), pred=(11, 10), score=0.7),
            KeypointData(img=0, idv=0, bodypart="b", gt=(20, 27), pred=(21, 20), score=0.5),
            KeypointData(img=0, idv=-1, bodypart="u1", gt=(30, 36), pred=(30, 32), score=0.2),
            KeypointData(img=0, idv=-1, bodypart="u2", gt=(2, 3), pred=(3, 3), score=0.7),
            KeypointData(img=0, idv=-1, bodypart="u3", gt=(20, 20), pred=(20, 22), score=0.9),
            KeypointData(img=1, idv=0, bodypart="a", gt=(15, 20), pred=(41, 10), score=0.7),
            KeypointData(img=1, idv=0, bodypart="b", gt=(20, 12), pred=(49, 20), score=0.5),
            KeypointData(img=1, idv=-1, bodypart="u1", gt=(17, 32), pred=(58, 20), score=0.2),
            KeypointData(img=1, idv=-1, bodypart="u2", gt=(37, 4), pred=(3, 3), score=0.7),
            KeypointData(img=1, idv=-1, bodypart="u3", gt=(12, 6), pred=(20, 22), score=0.9),
        ],
    ],
)
def test_evaluate_with_pcutoff_and_unique_bodyparts(
    pcutoff: float | list[float],
    keypoints: list[KeypointData],
) -> None:
    print()

    images = {d.image() for d in keypoints}
    individuals = list({d.idv for d in keypoints if d.idv != -1})
    bodyparts = list({d.bodypart for d in keypoints if d.idv != -1})
    unique_bodyparts = list({d.bodypart for d in keypoints if d.idv == -1})

    num_idv = len(individuals)
    num_bodyparts = len(bodyparts)
    num_unique = len(unique_bodyparts)

    gt, pred, gt_unique, pred_unique = {}, {}, {}, {}
    for img in images:
        gt[img] = np.zeros((num_idv, num_bodyparts, 3))
        pred[img] = np.zeros((num_idv, num_bodyparts, 3))
        gt_unique[img] = np.zeros((1, num_unique, 3))
        pred_unique[img] = np.zeros((1, num_unique, 3))

    errors, errors_cutoff = [], []
    for kpt in keypoints:
        img = kpt.image()
        if kpt.idv == -1:
            idv, bpt = 0, unique_bodyparts.index(kpt.bodypart)
            pcutoff_idx = bpt + len(bodyparts)  # offset by number of bodyparts
            gt_data, pred_data = gt_unique[img], pred_unique[img]
        else:
            idv, bpt = kpt.idv, bodyparts.index(kpt.bodypart)
            pcutoff_idx = bpt
            gt_data, pred_data = gt[img], pred[img]

        gt_data[idv, bpt, :2] = kpt.gt
        gt_data[idv, bpt, 2] = 2
        pred_data[idv, bpt, :2] = kpt.pred
        pred_data[idv, bpt, 2] = kpt.score

        if isinstance(pcutoff, list):
            bpt_cutoff = pcutoff[pcutoff_idx]
        else:
            bpt_cutoff = pcutoff

        errors.append(kpt.error())
        if kpt.score >= bpt_cutoff:
            errors_cutoff.append(kpt.error())

    print(errors)
    print(errors_cutoff)

    pose_runner = Mock()
    PREDICT.return_value = {
        img: {"bodyparts": pose, "unique_bodyparts": pred_unique[img]} for img, pose in pred.items()
    }
    loader = build_mock_loader(gt, num_idv, bodyparts, gt_unique, unique_bodyparts)
    results, preds = apis.evaluate(pose_runner, loader, mode="test", pcutoff=pcutoff)

    print("results", results)
    np.testing.assert_almost_equal(results["rmse"], np.mean(errors))
    np.testing.assert_almost_equal(results["rmse_pcutoff"], np.mean(errors_cutoff))
    if "rmse_detections" in results:
        np.testing.assert_almost_equal(results["rmse_detections"], np.mean(errors))
        np.testing.assert_almost_equal(results["rmse_detections_pcutoff"], np.mean(errors_cutoff))


class _StopAfterEvaluate(Exception):
    """Raised by the test to stop `evaluate_snapshot` once evaluation has run."""


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.get_inference_runners")
@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize(
    "pcutoff",
    [
        {"nose": 0.9, "left_ear": 0.4, "right_ear": 0.9, "top_left": 0.3},
        [0.9, 0.4, 0.9, 0.3],
    ],
)
def test_evaluate_snapshot_per_bodypart_pcutoff_with_comparison_bodyparts(
    mock_get_runners: Mock,
    pcutoff: dict[str, float] | list[float],
) -> None:
    """Per-bodypart cutoffs are applied to the bodyparts selected for evaluation.

    Synthetic data: one image, one individual. Bodypart predictions have score 0.5 and
    the unique bodypart prediction has score 0.35. With
    `comparison_bodyparts=["left_ear", "top_left"]`, both selected keypoints pass
    their cutoffs (0.4 and 0.3), so `rmse_pcutoff` covers both errors.
    """
    bodyparts = ["nose", "left_ear", "right_ear"]
    unique_bodyparts = ["top_left"]
    errors = {"nose": 5.0, "left_ear": 10.0, "right_ear": 20.0}
    unique_error = 2.0

    img = "img000.png"
    gt = {img: np.zeros((1, len(bodyparts), 3))}
    pred = {img: np.zeros((1, len(bodyparts), 3))}
    gt[img][..., 2] = 2
    pred[img][..., 2] = 0.5
    for i, bpt in enumerate(bodyparts):
        pred[img][0, i, 0] = errors[bpt]
    gt_unique = {img: np.zeros((1, 1, 3))}
    pred_unique = {img: np.zeros((1, 1, 3))}
    gt_unique[img][..., 2] = 2
    pred_unique[img][..., 2] = 0.35
    pred_unique[img][0, 0, 0] = unique_error

    PREDICT.return_value = {img: {"bodyparts": pred[img], "unique_bodyparts": pred_unique[img]}}
    mock_get_runners.return_value = (Mock(), None)
    loader = build_mock_loader(gt, 1, bodyparts, gt_unique, unique_bodyparts)
    loader.model_cfg["model"] = {"heads": {"bodypart": {"type": "HeatmapHead"}}}

    evaluation = apis.evaluation
    real_evaluate = evaluation.evaluate
    results = {}

    def _evaluate_then_stop(**kwargs):
        results.update(real_evaluate(**kwargs)[0])
        raise _StopAfterEvaluate

    with patch.object(evaluation, "evaluate", side_effect=_evaluate_then_stop):
        with pytest.raises(_StopAfterEvaluate):
            evaluation.evaluate_snapshot(
                cfg={"pcutoff": 0.6},
                loader=loader,
                snapshot=Mock(),
                scorer="scorer",
                comparison_bodyparts=["left_ear", "top_left"],
                pcutoff=pcutoff,
                bboxes_pcutoff=0.6,
            )

    expected = np.mean([errors["left_ear"], unique_error])
    np.testing.assert_almost_equal(results["rmse"], expected)
    np.testing.assert_almost_equal(results["rmse_pcutoff"], expected)


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
@pytest.mark.parametrize(
    "comparison_bodyparts, expected_bodyparts, expected_unique",
    [
        (None, [10.0, 11.0], [20.0, 21.0]),
        (["ear"], [11.0], []),
        (["ear", "top_left"], [11.0], [20.0]),
        (["top_left"], [], [20.0]),
    ],
)
def test_evaluate_returns_predictions_for_the_compared_bodyparts(
    comparison_bodyparts: list[str] | None,
    expected_bodyparts: list[float],
    expected_unique: list[float],
) -> None:
    """The returned predictions only hold the compared bodyparts and unique bodyparts,
    as `evaluate_snapshot` builds the predictions dataframe from them.

    Synthetic data: the x coordinate of each predicted keypoint identifies it.
    """
    bodyparts, unique_bodyparts = ["nose", "ear"], ["top_left", "top_right"]
    img = "img000.png"
    gt, gt_unique = {img: np.zeros((1, 2, 3))}, {img: np.zeros((1, 2, 3))}
    gt[img][..., 2] = 2
    gt_unique[img][..., 2] = 2
    pred, pred_unique = np.zeros((1, 2, 3)), np.zeros((1, 2, 3))
    pred[0, :, 0] = [10.0, 11.0]
    pred_unique[0, :, 0] = [20.0, 21.0]
    pred[..., 2] = pred_unique[..., 2] = 0.9

    PREDICT.return_value = {img: {"bodyparts": pred, "unique_bodyparts": pred_unique}}
    loader = build_mock_loader(gt, 1, bodyparts, gt_unique, unique_bodyparts)
    _, predictions = apis.evaluate(Mock(), loader, mode="test", comparison_bodyparts=comparison_bodyparts)

    np.testing.assert_array_equal(predictions[img]["bodyparts"][0, :, 0], expected_bodyparts)
    np.testing.assert_array_equal(predictions[img]["unique_bodyparts"][0, :, 0], expected_unique)


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
def test_evaluate_only_unique_bodyparts_with_identity() -> None:
    """Identity scores are computed for the bodyparts, so they are skipped when only
    unique bodyparts are compared (synthetic data)."""
    img = "img000.png"
    gt, gt_unique = {img: np.zeros((2, 2, 3))}, {img: np.zeros((1, 2, 3))}
    gt[img][..., 2] = gt_unique[img][..., 2] = 2
    pred_unique = np.ones((1, 2, 3))
    PREDICT.return_value = {
        img: {
            "bodyparts": np.zeros((2, 2, 3)),
            "unique_bodyparts": pred_unique,
            "identity_scores": np.tile(np.eye(2)[:, None, :], (1, 2, 1)),
        }
    }
    loader = build_mock_loader(gt, 2, ["nose", "ear"], gt_unique, ["top_left", "top_right"])
    loader.model_cfg["metadata"]["with_identity"] = True

    results, _ = apis.evaluate(Mock(), loader, mode="test", comparison_bodyparts=["top_left"])

    np.testing.assert_almost_equal(results["rmse"], np.sqrt(2))
    assert not any(name.startswith("id_head_") for name in results)


@patch("deeplabcut.pose_estimation_pytorch.apis.evaluation.predict", PREDICT)
def test_evaluate_no_compared_bodyparts_without_unique_bodyparts() -> None:
    """A selection matching none of the bodyparts of a project without unique
    bodyparts gives NaN metrics (synthetic data)."""
    img = "img000.png"
    gt = {img: np.zeros((1, 2, 3))}
    gt[img][..., 2] = 2
    PREDICT.return_value = {img: {"bodyparts": np.ones((1, 2, 3))}}
    loader = build_mock_loader(gt, 1, ["nose", "ear"])

    results, _ = apis.evaluate(Mock(), loader, mode="test", comparison_bodyparts=["tail"])

    assert all(np.isnan(results[name]) for name in ("rmse", "mAP", "mAR"))


ALL_BODYPARTS = data.PoseDatasetParameters(
    bodyparts=["nose", "left_ear", "right_ear"], unique_bpts=["top_left"], individuals=["a"]
)
SELECTED_BODYPARTS = data.PoseDatasetParameters(bodyparts=["left_ear"], unique_bpts=["top_left"], individuals=["a"])


@pytest.mark.parametrize(
    "pcutoff, eval_parameters, expected",
    [
        (0.7, SELECTED_BODYPARTS, 0.7),
        ([0.9, 0.4, 0.8, 0.3], ALL_BODYPARTS, [0.9, 0.4, 0.8, 0.3]),
        ([0.9, 0.4, 0.8, 0.3], SELECTED_BODYPARTS, [0.4, 0.3]),
        ({"left_ear": 0.4, "top_left": 0.3, "nose": 0.9}, SELECTED_BODYPARTS, [0.4, 0.3]),
        ({"left_ear": 0.4}, SELECTED_BODYPARTS, [0.4, 0.6]),  # missing keys default to 0.6
    ],
)
def test_get_evaluation_pcutoff(pcutoff, eval_parameters, expected):
    assert apis.evaluation._get_evaluation_pcutoff(pcutoff, ALL_BODYPARTS, eval_parameters) == expected


@pytest.mark.parametrize("pcutoff", [[0.4, 0.3], [0.9, 0.4, 0.8, 0.3, 0.5]])
def test_get_evaluation_pcutoff_rejects_list_not_matching_all_bodyparts(pcutoff):
    with pytest.raises(ValueError):
        apis.evaluation._get_evaluation_pcutoff(pcutoff, ALL_BODYPARTS, SELECTED_BODYPARTS)


def generate_data(
    num_images: int,
    num_individuals: int,
    num_bodyparts: int,
    error: list[float] | tuple[float, ...] | np.ndarray,
    cutoffs: list[float] | tuple[float, ...] | np.ndarray | None = None,
    error_cutoff: list[float] | tuple[float, ...] | np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    num_elems = num_individuals * num_bodyparts
    shape = num_individuals, num_bodyparts, 3
    error = np.asarray(error)
    coord_error = (np.sqrt(2) / 2) * error

    gt, pred = {}, {}
    for img in range(num_images):
        gt_pose = 100 * np.arange(3 * num_elems, dtype=float).reshape(shape)
        gt_pose[..., 2] = 2
        gt[f"img_{img:04d}.png"] = gt_pose

        pred_pose = np.ones(shape, dtype=float)
        pred_pose[..., :2] = gt_pose[..., :2]
        pred_pose[:, :, 0] += coord_error
        pred_pose[:, :, 1] += coord_error
        pred[f"img_{img:04d}.png"] = pred_pose

    if error_cutoff is not None and cutoffs is not None:
        for img in range(num_images):
            gt_pose = 100 * np.arange(3 * num_elems, dtype=float).reshape(shape)
            gt_pose[..., 2] = 2
            gt[f"img_{num_images + img:04d}.png"] = gt_pose

            pred_pose = np.ones(shape, dtype=float)
            pred_pose[..., :2] = gt_pose[..., :2]
            pred_pose[..., 2] = cutoffs
            pred_pose[:, :, 0] += coord_error
            pred_pose[:, :, 1] += coord_error
            pred[f"img_{num_images + img:04d}.png"] = pred_pose

    return gt, pred


def build_mock_loader(
    gt: dict[str, np.ndarray],
    num_individuals: int,
    bodyparts: list[str] | tuple[str, ...],
    gt_unique: dict[str, np.ndarray] | None = None,
    unique: list[str] | tuple[str, ...] | None = None,
) -> Mock:
    if unique is None:
        unique = []

    def _gt(mode: str, unique_bodypart: bool = False) -> dict[str, np.ndarray]:
        if unique_bodypart:
            print("LOADING UNIQUE GT")
            return gt_unique
        print("LOADING GT")
        return gt

    individuals = [f"animal_{i:03d}" for i in range(num_individuals)]
    loader = Mock()
    loader.get_dataset_parameters.return_value = data.PoseDatasetParameters(
        bodyparts=bodyparts,
        unique_bpts=unique,
        individuals=individuals,
    )
    loader.ground_truth_keypoints = _gt
    loader.model_cfg = {
        "metadata": {
            "bodyparts": bodyparts,
            "unique_bodyparts": unique,
            "individuals": individuals,
            "with_identity": False,
        },
        "train_settings": {},
    }
    return loader


SCORE_INDEX = [
    "%Training dataset",
    "Shuffle number",
    "Training epochs",
    "Detector epochs (TD only)",
    "pcutoff",
]


def _scores_df(epochs: int, **metrics_) -> pd.DataFrame:
    """Builds a one-row scores dataframe, as `evaluate_snapshot` does."""
    scores = {
        "%Training dataset": 95,
        "Shuffle number": 1,
        "Training epochs": epochs,
        "Detector epochs (TD only)": -1,
        "pcutoff": 0.6,
        **metrics_,
    }
    return pd.DataFrame([scores]).set_index(SCORE_INDEX)


def test_combined_results_do_not_resurrect_stale_scores(tmp_path) -> None:
    """Re-evaluating a snapshot must replace its row, not backfill NaN cells.

    `mAP` is NaN whenever OKS cannot be computed (see issue #3518). Merging with
    `combine_first` would fill it from the previous evaluation, reporting a stale
    score for a metric that is not computable for the project.
    """
    evaluation_folder = tmp_path / "evaluation-results" / "iteration-0"
    evaluation_folder.mkdir(parents=True)
    scores_path = evaluation_folder / "model-results.csv"
    combined_path = tmp_path / "evaluation-results" / "CombinedEvaluation-results.csv"

    # First evaluation of two snapshots, both with a computable mAP
    for epochs, m_ap in ((100, 42.0), (200, 50.0)):
        apis.evaluation.save_evaluation_results(
            _scores_df(epochs, **{"test rmse": 3.0, "test mAP": m_ap}),
            scores_path,
            print_results=False,
            pcutoff=0.6,
        )

    # Re-evaluate the first snapshot only, this time with an undefined mAP
    apis.evaluation.save_evaluation_results(
        _scores_df(100, **{"test rmse": 3.5, "test mAP": float("nan")}),
        scores_path,
        print_results=False,
        pcutoff=0.6,
    )

    combined = pd.read_csv(combined_path, index_col=[0, 1, 2, 3, 4])
    reevaluated = combined.xs(100, level="Training epochs")
    assert np.isnan(reevaluated["test mAP"].item()), "stale mAP was resurrected"
    assert reevaluated["test rmse"].item() == 3.5

    # The row for the snapshot that was not re-evaluated must survive untouched
    untouched = combined.xs(200, level="Training epochs")
    assert untouched["test mAP"].item() == 50.0
    assert untouched["test rmse"].item() == 3.0
