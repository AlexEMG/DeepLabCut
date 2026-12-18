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
"""MouseLite as a pose model for SuperAnimal-TopViewMouse video inference.

Select it with ``model_name="mouselite"`` in ``video_inference_superanimal``. The
``mouselite`` package is optional and only imported when a runner is built.
"""

from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite.runner import (
    MOUSELITE_MODEL_NAME,
    MOUSELITE_SUPERANIMAL,
    MouseLiteInferenceRunner,
    is_mouselite_available,
    keypoints_to_prediction,
)

__all__ = [
    "MOUSELITE_MODEL_NAME",
    "MOUSELITE_SUPERANIMAL",
    "MouseLiteInferenceRunner",
    "is_mouselite_available",
    "keypoints_to_prediction",
]
