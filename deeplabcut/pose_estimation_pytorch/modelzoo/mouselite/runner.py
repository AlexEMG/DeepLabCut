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
"""An inference runner that predicts poses with a MouseLite keypoints model.

MouseLite (https://github.com/juan-cobos/mouselite) fine-tunes RF-DETR to detect
mice and place the SuperAnimal-TopViewMouse keypoints on them in a single pass, so
it needs no separate detector. ``mouselite`` is an optional dependency, imported only
when a runner is built.
"""

# kpt_refactor - Needs attention when refactoring keypoints

from __future__ import annotations

import importlib.util
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import supervision as sv

MOUSELITE_MODEL_NAME = "mouselite"
#: The SuperAnimal dataset whose bodyparts MouseLite predicts, in the same order.
MOUSELITE_SUPERANIMAL = "superanimal_topviewmouse"


def is_mouselite_available() -> bool:
    """Whether the optional ``mouselite`` package is installed."""
    return importlib.util.find_spec("mouselite") is not None


def keypoints_to_prediction(keypoints: sv.KeyPoints, max_individuals: int) -> dict[str, np.ndarray]:
    """Lay out one image's MouseLite keypoints as a DeepLabCut pose prediction.

    The ``max_individuals`` most confident detections are kept, most confident first.
    Rows for individuals that were not detected are filled with -1, as DeepLabCut's
    own pose runners do.

    Args:
        keypoints: An RF-DETR keypoints prediction, carrying the model's boxes as
            ``data["xyxy"]``.
        max_individuals: Number of individuals in the output.

    Returns:
        A dict with ``"bodyparts"`` of shape ``(max_individuals, num_bodyparts, 3)``
        holding ``x, y, likelihood``, and the kept detections' ``"bboxes"`` (as
        ``x, y, w, h``) and ``"bbox_scores"``.
    """
    keypoints = keypoints[np.argsort(-keypoints.detection_confidence, kind="stable")[:max_individuals]]
    n, num_bodyparts = keypoints.xy.shape[:2]

    bodyparts = -np.ones((max_individuals, num_bodyparts, 3), dtype=float)
    bodyparts[:n, :, :2] = keypoints.xy
    bodyparts[:n, :, 2] = keypoints.keypoint_confidence

    xyxy = np.asarray(keypoints.data["xyxy"], dtype=float).reshape(n, 4)
    return {
        "bodyparts": bodyparts,
        "bboxes": np.concatenate([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]], axis=1),
        "bbox_scores": np.asarray(keypoints.detection_confidence, dtype=float),
    }


class MouseLiteInferenceRunner:
    """Runs a MouseLite keypoints model where DeepLabCut expects a pose runner.

    It provides the part of the ``InferenceRunner`` interface that
    ``video_inference`` uses: ``batch_size`` and ``inference``. MouseLite finds the
    animals itself, so no detector runner is needed and context passed with the
    images (e.g. bounding boxes) is ignored.

    Args:
        max_individuals: Maximum number of animals per frame.
        checkpoint: A fine-tuned MouseLite keypoints checkpoint. Defaults to the
            released MouseLite weights, downloaded from the Hugging Face Hub.
        batch_size: Number of frames per model call.
        bbox_threshold: Detections less confident than this are dropped.
        nms_threshold: IoU above which overlapping detections are suppressed.
        num_bodyparts: Number of keypoints the model must predict.
        device: Device to run the model on, e.g. ``"auto"``, ``"cuda:0"`` or ``"cpu"``.
    """

    def __init__(
        self,
        max_individuals: int,
        checkpoint: str | Path | None = None,
        batch_size: int = 1,
        bbox_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        num_bodyparts: int | None = None,
        device: str | None = None,
    ):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer; is {batch_size}")
        try:
            from mouselite.models import get_model
        except ImportError as err:
            raise ImportError(
                "The MouseLite model needs the `mouselite` package (Python >= 3.11, "
                "NumPy >= 2): `pip install 'mouselite>=0.1.3'`."
            ) from err

        self.max_individuals = max_individuals
        self.batch_size = batch_size
        self.bbox_threshold = bbox_threshold
        self.nms_threshold = nms_threshold
        self.num_bodyparts = num_bodyparts
        self.model = get_model("keypoints", checkpoint=checkpoint, batch_size=batch_size, device=device)

    def inference(
        self,
        images: Iterable[np.ndarray | tuple[np.ndarray, dict[str, Any]]],
        shelf_writer=None,
    ) -> list[dict[str, np.ndarray]]:
        """Predicts poses for RGB images.

        Args:
            images: RGB images as arrays, optionally with a context dict (ignored).
            shelf_writer: If given, predictions are written to it instead of being
                returned.

        Returns:
            One DeepLabCut prediction dict per image (see ``keypoints_to_prediction``),
            or an empty list when a ``shelf_writer`` is given.
        """
        results = []
        batch = []
        for image in images:
            batch.append(image[0] if isinstance(image, tuple) else image)
            if len(batch) == self.batch_size:
                results += self._predict_batch(batch, shelf_writer)
                batch = []
        if batch:
            results += self._predict_batch(batch, shelf_writer)
        return results

    def _predict_batch(self, images: list[np.ndarray], shelf_writer) -> list[dict[str, np.ndarray]]:
        import supervision as sv

        outputs = self.model.predict(images, threshold=self.bbox_threshold, include_source_image=False)
        if not isinstance(outputs, list):
            outputs = [outputs]

        predictions = []
        for keypoints in outputs:
            if not isinstance(keypoints, sv.KeyPoints):
                raise TypeError(f"Expected keypoint predictions from MouseLite, got {type(keypoints).__name__}.")
            if self.num_bodyparts is not None and keypoints.xy.shape[1] != self.num_bodyparts:
                raise ValueError(
                    f"The MouseLite model predicts {keypoints.xy.shape[1]} keypoints, but "
                    f"{self.num_bodyparts} bodyparts are expected."
                )
            if len(keypoints) > 1:
                # NMS on the model's own boxes, as MouseLite's pipeline does.
                # (KeyPoints.with_nms would use boxes fitted around the keypoints.)
                keep = sv.box_non_max_suppression(
                    np.column_stack([keypoints.data["xyxy"], keypoints.detection_confidence]),
                    iou_threshold=self.nms_threshold,
                )
                keypoints = keypoints[keep]
            prediction = keypoints_to_prediction(keypoints, self.max_individuals)
            if shelf_writer is not None:
                shelf_writer.add_prediction(bodyparts=prediction["bodyparts"])
            else:
                predictions.append(prediction)
        return predictions
