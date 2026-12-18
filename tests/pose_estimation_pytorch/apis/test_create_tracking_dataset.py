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
"""Tests method to create the tracking dataset in PyTorch."""

from pathlib import Path

import numpy as np
import pytest
import torch

import deeplabcut.pose_estimation_pytorch as dlc_torch
import deeplabcut.pose_estimation_pytorch.apis.tracking_dataset as tracking_dataset
import deeplabcut.pose_estimation_pytorch.models as models
import deeplabcut.pose_estimation_pytorch.runners.shelving as shelving
import deeplabcut.pose_tracking_pytorch.create_dataset as create_dataset


class MockLoader(dlc_torch.Loader):
    """Mock loader for data."""

    def __init__(self, tmp_folder: Path, bodyparts: list[str] | None = None):
        if bodyparts is None:
            bodyparts = ["nose", "left_eye", "right_eye", "tail_base"]
        self.bodyparts = bodyparts

        model_config_path = tmp_folder / "pytorch_config.yaml"
        dlc_torch.config.make_pytorch_pose_config(
            project_config=dlc_torch.config.make_basic_project_config(
                dataset_path=str(tmp_folder),
                bodyparts=self.bodyparts,
                max_individuals=3,
            ),
            pose_config_path=tmp_folder / "pytorch_config.yaml",
            net_type="resnet_50",
            save=True,
        )
        super().__init__(
            str(tmp_folder),
            str(tmp_folder / "labeled-data"),
            model_config_path,
        )

    def load_data(self, mode: str = "train") -> dict[str, list[dict]]:
        return {
            "annotations": [],
            "categories": [],
            "images": [],
        }

    def get_dataset_parameters(self) -> dlc_torch.PoseDatasetParameters:
        return dlc_torch.PoseDatasetParameters(
            bodyparts=self.bodyparts,
            unique_bpts=[],
            individuals=self.model_cfg["metadata"]["individuals"],
        )


def test_build_feature_extraction_runner(tmp_path_factory):
    tmp_folder = Path(tmp_path_factory.mktemp("tmp-project"))

    loader = MockLoader(tmp_folder=tmp_folder)
    model = models.PoseModel.build(loader.model_cfg["model"])
    snapshot_path = loader.model_folder / "snapshot.pt"
    torch.save(dict(model=model.state_dict()), snapshot_path)
    _ = tracking_dataset.build_feature_extraction_runner(
        loader=loader,
        snapshot_path=snapshot_path,
        device="cpu",
        batch_size=1,
    )


@pytest.mark.parametrize("num_frames", [10, 100])
def test_save_train_triplets_finds_features(tmp_path, num_frames):
    """Triplet frames must be looked up with the key width used by the feature shelf
    writer, also when the number of frames is a power of ten (regression test)."""
    pose_cfg = {"all_joints": [[0], [1]], "all_joints_names": ["nose", "tail_base"]}
    feature_path = tmp_path / "video_bpt_features.pickle"
    writer = shelving.FeatureShelfWriter(pose_cfg, feature_path, num_frames=num_frames)
    writer.open()
    rng = np.random.default_rng(0)
    coordinates = []
    for _ in range(num_frames):
        # synthetic data: one assembly, 2 bodyparts, a 4-dim feature per bodypart
        bodyparts = rng.random((1, 2, 3)) * 100
        coordinates.append(bodyparts[0, :, :2])
        writer.add_prediction(bodyparts, features=rng.random((1, 2, 4)))
    writer.close()

    triplet = [(coordinates[f], f) for f in (1, 2, num_frames - 1)]
    out_path = tmp_path / "triplets.npy"
    create_dataset.save_train_triplets(str(feature_path), [triplet], str(out_path))
    assert np.load(out_path).shape == (1, 3, 2, 4)
