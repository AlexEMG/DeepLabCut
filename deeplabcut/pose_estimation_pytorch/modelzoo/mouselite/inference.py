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
"""SuperAnimal video inference with MouseLite as the pose model."""

from __future__ import annotations

import warnings
from pathlib import Path

from deeplabcut.modelzoo.utils import get_super_animal_project_cfg
from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite.runner import (
    MOUSELITE_MODEL_NAME,
    MOUSELITE_SUPERANIMAL,
    MouseLiteInferenceRunner,
)


def build_mouselite_model_cfg(max_individuals: int) -> dict:
    """The model config metadata DeepLabCut needs to save MouseLite predictions."""
    project_cfg = get_super_animal_project_cfg(MOUSELITE_SUPERANIMAL)
    return {
        "metadata": {
            "bodyparts": list(project_cfg["bodyparts"]),
            "unique_bodyparts": [],
            "individuals": [f"animal{i}" for i in range(max_individuals)],
        }
    }


def mouselite_scorer_path(checkpoint: str | Path | None) -> str | Path:
    """The path that names the scorer: ``mouselite``, or ``mouselite_<stem>`` for a custom checkpoint."""
    if checkpoint is None:
        return MOUSELITE_MODEL_NAME
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(f"{MOUSELITE_MODEL_NAME}_{checkpoint.name}")


def _video_inference_mouselite(
    videos: str | list,
    superanimal_name: str,
    max_individuals: int,
    pcutoff: float,
    batch_size: int = 1,
    cropping: list[int] | None = None,
    dest_folder: str | Path | None = None,
    detector_name: str | None = None,
    video_adapt: bool = False,
    customized_pose_checkpoint: str | Path | None = None,
    plot_bboxes: bool = True,
    bboxes_pcutoff: float = 0.9,
    create_labeled_video: bool = True,
    device: str | None = "auto",
) -> dict:
    """Run ``video_inference_superanimal`` with MouseLite as the pose model.

    Called by ``video_inference_superanimal`` when ``model_name="mouselite"``; see
    there for the arguments.
    """
    from deeplabcut.pose_estimation_pytorch.modelzoo.inference import (
        _video_inference_superanimal,
    )

    if superanimal_name != MOUSELITE_SUPERANIMAL:
        raise ValueError(
            f"MouseLite predicts the {MOUSELITE_SUPERANIMAL} bodyparts; "
            f"use superanimal_name={MOUSELITE_SUPERANIMAL!r} (got {superanimal_name!r})."
        )
    if video_adapt:
        raise NotImplementedError(
            "Video adaptation is not available for MouseLite. Fine-tune MouseLite with "
            "`mouselite train` and pass the checkpoint as `customized_pose_checkpoint`."
        )
    if detector_name is not None:
        warnings.warn(
            f"MouseLite detects the animals itself; detector_name={detector_name!r} is ignored.",
            stacklevel=3,
        )

    model_cfg = build_mouselite_model_cfg(max_individuals)
    pose_runner = MouseLiteInferenceRunner(
        max_individuals=max_individuals,
        checkpoint=customized_pose_checkpoint,
        batch_size=batch_size,
        num_bodyparts=len(model_cfg["metadata"]["bodyparts"]),
        device=device,
    )
    return _video_inference_superanimal(
        videos,
        superanimal_name,
        model_cfg=model_cfg,
        model_snapshot_path=mouselite_scorer_path(customized_pose_checkpoint),
        detector_snapshot_path=None,
        max_individuals=max_individuals,
        pcutoff=pcutoff,
        batch_size=batch_size,
        cropping=cropping,
        dest_folder=dest_folder,
        plot_bboxes=plot_bboxes,
        bboxes_pcutoff=bboxes_pcutoff,
        create_labeled_video=create_labeled_video,
        pose_runner=pose_runner,
    )
