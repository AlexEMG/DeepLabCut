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
import numpy as np
import pytest
import torch

from deeplabcut.core.inferenceutils import Assembly
from deeplabcut.pose_estimation_pytorch.models.predictors.paf_predictor import PartAffinityFieldPredictor

N_MULTI, N_UNIQUE = 4, 1
GRAPH = [(0, 1), (0, 2), (0, 3)]


def _predictor() -> PartAffinityFieldPredictor:
    return PartAffinityFieldPredictor(
        num_animals=2,
        num_multibodyparts=N_MULTI,
        num_uniquebodyparts=N_UNIQUE,
        graph=GRAPH,
        edges_to_keep=list(range(len(GRAPH))),
        locref_stdev=7.2801,
        nms_radius=5,
        sigma=1.0,
        min_affinity=0.05,
        return_preds=True,
    )


def _outputs(heatmap_logits: torch.Tensor) -> dict[str, torch.Tensor]:
    batch_size, n_joints, height, width = heatmap_logits.shape
    return {
        "heatmap": heatmap_logits,
        "locref": torch.zeros(batch_size, 2 * n_joints, height, width),
        "paf": torch.rand(batch_size, 2 * len(GRAPH), height, width),
    }


@pytest.mark.parametrize("batch_size", [1, 2])
def test_paf_predictor_without_peaks_returns_empty_preds_per_image(batch_size):
    """Regression for #3641: PAF graph pruning reads ``preds`` of images without any peak."""
    logits = torch.full((batch_size, N_MULTI + N_UNIQUE, 32, 32), -20.0)
    out = _predictor()(8, _outputs(logits))

    assert out["poses"].shape == (batch_size, 2, N_MULTI, 5)
    assert torch.all(out["poses"] == -1)
    assert isinstance(out["preds"], list)
    assert len(out["preds"]) == batch_size
    for preds in out["preds"]:
        assert preds["costs"] == {}
        assert all(xy.shape == (0, 2) for xy in preds["coordinates"][0])


def test_paf_predictor_keeps_single_peak_at_origin():
    """A lone peak at (image 0, bodypart 0, row 0, col 0) has an all-zero index row."""
    logits = torch.full((1, N_MULTI + N_UNIQUE, 32, 32), -20.0)
    logits[0, 0, 0, 0] = 20.0
    out = _predictor()(8, _outputs(logits))

    coordinates = out["preds"][0]["coordinates"][0]
    assert coordinates[0].shape == (1, 2)
    assert all(xy.shape == (0, 2) for xy in coordinates[1:])


def test_affinity_is_python_float_when_empty():
    assembly = Assembly(size=4)
    assert assembly.n_links == 0
    assert type(assembly.affinity) is float


def test_affinity_is_python_float_with_numpy_accumulation():
    assembly = Assembly(size=4)
    assembly._affinity = np.float32(1.5)
    assembly._links = [object(), object()]
    assert type(assembly.affinity) is float


def test_affinity_assigns_into_float_tensor():
    """Regression: numpy.float32 into a torch tensor raises under NumPy 2."""
    assembly = Assembly(size=4)
    assembly._affinity = np.float32(0.75)
    assembly._links = [object()]
    poses = -torch.ones((1, 1, 4, 5))
    poses[0, 0, :, 4] = assembly.affinity
    assert torch.allclose(poses[0, 0, :, 4], torch.full((4,), 0.75))
