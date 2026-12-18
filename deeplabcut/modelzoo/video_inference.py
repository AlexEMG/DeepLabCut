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
from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Sequence
from pathlib import Path

import torch
from dlclibrary.dlcmodelzoo.modelzoo_download import download_huggingface_model

from deeplabcut.core.deprecation import renamed_parameter
from deeplabcut.modelzoo.utils import get_super_animal_scorer
from deeplabcut.pose_estimation_pytorch.config import PoseConfig
from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite.runner import MOUSELITE_MODEL_NAME
from deeplabcut.pose_estimation_pytorch.modelzoo.train_from_coco import adaptation_train
from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (
    get_snapshot_folder_path,
    get_super_animal_snapshot_path,
)
from deeplabcut.utils.auxiliaryfunctions import get_deeplabcut_path
from deeplabcut.utils.pseudo_label import (
    dlc3predictions_2_annotation_from_video,
    video_to_frames,
)

logger = logging.getLogger(__name__)


def get_checkpoint_epoch(checkpoint_path):
    """Load a PyTorch checkpoint and return the current epoch number.

    Args:
        checkpoint_path (str): Path to the checkpoint file

    Returns:
        int: Current epoch number, or 0 if not found
    """
    # For reading metadata, it is recommended to load onto the CPU
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "metadata" in checkpoint and "epoch" in checkpoint["metadata"]:
        return checkpoint["metadata"]["epoch"]
    else:
        return 0


@renamed_parameter(old="videotype", new="video_extensions", since="3.0.0")
def video_inference_superanimal(
    videos: str | list,
    superanimal_name: str,
    model_name: str,
    detector_name: str | None = None,
    scale_list: list | None = None,
    video_extensions: str | Sequence[str] | None = None,
    dest_folder: str | Path | None = None,
    cropping: list[int] | None = None,
    video_adapt: bool = False,
    plot_trajectories: bool = False,
    batch_size: int = 1,
    detector_batch_size: int = 1,
    pcutoff: float = 0.1,
    adapt_iterations: int = 1000,
    pseudo_threshold: float = 0.1,
    bbox_threshold: float = 0.9,
    detector_epochs: int = 4,
    pose_epochs: int = 4,
    max_individuals: int = 10,
    video_adapt_batch_size: int = 8,
    device: str | None = "auto",
    customized_pose_checkpoint: str | None = None,
    customized_detector_checkpoint: str | None = None,
    customized_model_config: str | None = None,
    plot_bboxes: bool = True,
    create_labeled_video: bool = True,
    fmpose_return_3d: bool = False,
):
    """This function performs inference on videos using a pretrained SuperAnimal model.

    IMPORTANT: Note that since we have both TensorFlow and PyTorch Engines, we will
    route the engine based on the model you select:

        * dlcrnet -> TensorFlow
        * all others - > PyTorch

    Args:
        videos (str or list): The path to the video or a list of paths to videos.
        superanimal_name (str): The name of the SuperAnimal dataset for which to load a
            pre-trained model.
        model_name (str): The model architecture to use for inference.
            ``"mouselite"`` (``superanimal_topviewmouse`` only) needs no detector,
            does not support ``video_adapt``, and requires the ``mouselite`` package.
        detector_name (str): For top-down models (only available with the PyTorch
            framework), the type of object detector to use for inference.
        scale_list (list): A list of different resolutions for the spatial pyramid. Used
            only for bottom up models.
        video_extensions (str | Sequence[str] | None, optional):
            Checks for the extension of the video in case the input to the
            video is a directory. Only videos with this extension are analyzed. The
            default is ``.mp4``.
        dest_folder (str | Path | None, optional): The path to the folder where the results should be saved.
        cropping (list or None, optional): Only for SuperAnimal models running with the
            PyTorch engine. List of cropping coordinates as [x1, x2, y1, y2]. Note that
            the same cropping parameters will then be used for all videos. If different
            video crops are desired, run ``video_inference_superanimal`` on individual
            videos with the corresponding cropping coordinates. Defaults to None.
        video_adapt (bool): Whether to perform video adaptation. The default is False.
            You only need to perform it on one video because the adaptation generalizes
            to all videos that are similar.
        plot_trajectories (bool): Whether to plot the trajectories. The default is
            False.
        batch_size (int): The batch size to use for video inference. Only for PyTorch
            models.
        detector_batch_size (int): The batch size to use for the detector during video
            inference. Only for PyTorch.
        pcutoff (float): The p-value cutoff for the confidence of the prediction. The
            default is 0.1.
        adapt_iterations (int): Number of iterations for adaptation training.
            Empirically 1000 is sufficient.
        bbox_threshold (float): The pseudo-label threshold for the confidence of the
            detector. The default is 0.9.
        detector_epochs (int): Used in the PyTorch engine. The number of epochs for
            training the detector. The default is 4.
        pose_epochs (int): Used in the PyTorch engine. The number of epochs for training
            the pose estimator. The default is 4.
        pseudo_threshold (float): The pseudo-label threshold for the confidence of the
            prediction. The default is 0.1.
        max_individuals (int): The maximum number of individuals in the video. The
            default is 30. Used only for top down models.
        video_adapt_batch_size (int): The batch size to use for video adaptation.
        device (str): The device to use for inference. The default is None (CPU). Used
            only for PyTorch models.
        customized_pose_checkpoint (str): Used in the PyTorch engine. If specified, it
            replaces the default pose checkpoint.
        customized_detector_checkpoint (str): Used in the PyTorch engine. If specified,
            it replaces the default detector checkpoint.
        customized_model_config (str): Used for loading customized model config. Only
            supported in Pytorch.
        plot_bboxes (bool): If using Top-Down approach, whether to plot the detector's
            bounding boxes. The default is True.
        create_labeled_video (bool): Specifies if a labeled video needs to be created,
            True by default.
        fmpose_return_3d (bool): Only used when ``model_name`` starts with
            ``"fmpose3d"``. If True, include in-memory 3D poses in the return payload
            (per video: ``{"df_2d": ..., "df_3d": ...}``). If False (default), keep the
            legacy return payload with only the 2D DataFrame per video.

    Raises:
        NotImplementedError: If the model is not found in the modelzoo.

    Warns:
        UserWarning: If an fmpose3d ``model_name`` is used with a mismatched ``superanimal_name``.

    Note:
        (Model Explanation) SuperAnimal-Quadruped:
        `superanimal_quadruped` models aim to work across a large range of quadruped
        animals, from horses, dogs, sheep, rodents, to elephants. The camera perspective
        is orthogonal to the animal ("side view"), and most of the data includes the
        animals face (thus the front and side of the animal). You will note we have
        several variants that differ in speed vs. performance, so please do test them
        out on your data to see which is best suited for your application. Also note we
        have a "video adaptation" feature, which lets you adapt your data to the model
        in a self-supervised way. No labeling needed!

        All model snapshots are automatically downloaded to modelzoo/checkpoints when
        used.

        - PLEASE SEE THE FULL DATASHEET: https://zenodo.org/records/10619173
        - MORE DETAILS ON THE MODELS (detector, pose estimators):
            https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped
        - We provide several models:
            - `hrnet_w32` (Top-Down pose estimation model, PyTorch engine)
                An `hrnet_w32` is a top-down model that is paired with a detector. That
                means it takes a cropped image from an object detector and predicts the
                keypoints. When selecting this variant, a `detector_name` must be set
                with one of the provided object detectors.
            - `dlcrnet` (TensorFlow engine)
                This is a bottom-up model that predicts all keypoints then groups them
                into individuals. This can be faster, but more error prone.
        - We provide one object detector (only for the PyTorch engine):
            - `fasterrcnn_resnet50_fpn_v2`
                This is a FasterRCNN model with a ResNet backbone, see
                https://pytorch.org/vision/stable/models/faster_rcnn.html

        (Model Explanation) SuperAnimal-TopViewMouse:
        `superanimal_topviewmouse` aims to work across lab mice in different lab settings
        from a top-view perspective; this is very polar in many behavioral assays in
        freely moving mice.

        All model snapshots are automatically downloaded to modelzoo/checkpoints when
        used.

        - [PLEASE SEE THE FULL DATASHEET HERE](https://zenodo.org/records/10618947)
        - [MORE DETAILS ON THE MODELS (detector, pose estimators)](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse)
        - We provide several models:
            - `hrnet_w32` (Top-Down pose estimation model, PyTorch engine)
                An `hrnet_w32` is a top-down model that is paired with a detector. That
                means it takes a cropped image from an object detector and predicts the
                keypoints. When selecting this variant, a `detector_name` must be set
                with one of the provided object detectors.
            - `dlcrnet` (TensorFlow engine)
                This is a bottom-up model that predicts all keypoints then groups them
                into individuals. This can be faster, but more error prone.
        - We provide one object detector (only for the PyTorch engine):
            - `fasterrcnn_resnet50_fpn_v2`
                This is a FasterRCNN model with a ResNet backbone, see
                https://pytorch.org/vision/stable/models/faster_rcnn.html

        (Model Explanation) SuperAnimal-Bird:
        `superanimal_superbird` model aims to work on various bird species. It was
        developed during the 2024 DLC AI Residency Program. More info can be
        [found here](https://deeplabcut.medium.com/deeplabcut-ai-residency-2024-recap-working-with-the-superanimal-bird-model-and-dlc-3-0-live-e55807ca2c7c)

        (Model Explanation) SuperAnimal-HumanBody:
        `superanimal_humanbody` models aim to work across human body pose estimation
        from various camera perspectives and environments. The models are designed to
        handle different human poses, activities, and lighting conditions commonly
        found in human motion analysis, sports analysis, and behavioral studies.

        All model snapshots are automatically downloaded to modelzoo/checkpoints when
        used.

        - We provide:
            - `rtmpose_x` (Top-Down pose estimation model, PyTorch engine)
                An `rtmpose_x` is a top-down model that is paired with a detector. That
                means it takes a cropped image from an object detector and predicts the
                keypoints. When selecting this variant, a `detector_name` must be set
                with one of the provided object detectors. This model uses 17 body parts
                in the COCO body7 format.
        - The following object detectors can be used:
            - `fasterrcnn_mobilenet_v3_large_fpn` (default)
                This is a FasterRCNN model with a MobileNet backbone
            - `fasterrcnn_resnet50_fpn`
            - `fasterrcnn_resnet50_fpn_v2`
            For more info, see https://pytorch.org/vision/stable/models/faster_rcnn.html

        Tips:
        * max_individuals: make sure you correctly give the number of individuals. Our
            inference api will only give up to max_individuals number of predictions.
        * pseudo_threshold: the higher you set, the more aggressive you filter low
            confidence predictions during video adaptation.
        * bbox_threshold: the higher you set, the more aggressive you filter low
            confidence bounding boxes during video adaptation. Different from our paper,
            we now add video adaptation to the object detector as well.
        * detector_epochs and pose_epochs do not need to be to high as video adaptation
            does not require too much training. However, you can make them higher if you
            see a substaintial gain in the training logs.
        * scale_list: it's recommended to leave this as empty list []. Empirically
            [200, 300, 400] works well. We needed to do this as bottom-up models in
            TensorFlow are sensitive to the scales of the image. If you find your
            predictions not good without scale_list or it's too hard to find the right
            scale_list, you can try to use the PyTorch engine.

    Examples:
        Using the module import path:

            import deeplabcut.modelzoo.video_inference.video_inference_superanimal as video_inference_superanimal
            video_inference_superanimal(
                videos=["/mnt/md0/shaokai/DLCdev/3mice_video1_short.mp4"],
                superanimal_name="superanimal_topviewmouse",
                model_name="hrnet_w32",
                detector_name="fasterrcnn_resnet50_fpn_v2",
                video_adapt=True,
                max_individuals=3,
                pseudo_threshold=0.1,
                bbox_threshold=0.9,
                detector_epochs=4,
                pose_epochs=4,
            )
        Using ``scale_list``:

            from deeplabcut.modelzoo.video_inference import video_inference_superanimal
            videos = ["/path/to/my/video.mp4"]
            superanimal_name = "superanimal_topviewmouse"
            video_extensions = "mp4"
            scale_list = [200, 300, 400]
            video_inference_superanimal(
                videos,
                superanimal_name,
                model_name="hrnet_w32",
                detector_name="fasterrcnn_resnet50_fpn_v2",
                scale_list=scale_list,
                video_extensions=video_extensions,
                video_adapt=True,
            )
    """
    if scale_list is None:
        scale_list = []
    if dest_folder is not None:
        dest_folder = Path(dest_folder)
    if not model_name.startswith("fmpose3d"):
        print(f"Running video inference on {videos} with {superanimal_name}_{model_name}")
    dlc_root_path = get_deeplabcut_path()
    modelzoo_path = dlc_root_path / "modelzoo"
    with (modelzoo_path / "models_to_framework.json").open() as _f:
        available_architectures = json.load(_f)
    framework = available_architectures[model_name]
    print(f"Using {framework} for model {model_name}")
    if framework == "tensorflow":
        from deeplabcut.pose_estimation_tensorflow.modelzoo.api.superanimal_inference import (
            _video_inference_superanimal,
        )

        weight_folder = get_snapshot_folder_path() / f"{superanimal_name}_{model_name}"
        if not weight_folder.exists():
            download_huggingface_model(superanimal_name, target_dir=str(weight_folder), rename_mapping=None)

        if isinstance(videos, str):
            videos = [videos]
        _video_inference_superanimal(
            videos,
            superanimal_name,
            model_name,
            scale_list,
            video_extensions,
            video_adapt,
            plot_trajectories,
            pcutoff,
            adapt_iterations,
            pseudo_threshold,
            create_labeled_video=create_labeled_video,
        )
    elif framework == "pytorch":
        if model_name.startswith("fmpose3d"):
            logger.info("Running video inference on %s using %s", videos, model_name)

            recommended_superanimal_name = {
                "fmpose3d_animals": "quadruped",
                "fmpose3d_humans": "human",
            }.get(model_name)

            provided_superanimal_name = superanimal_name or "<not provided>"
            if superanimal_name != recommended_superanimal_name:
                warnings.warn(
                    "For FMPose3D models, model selection is driven by 'model_name'. But for API "
                    "consistency, it is recommended to set 'superanimal_name' to the corresponding value."
                    f"Provided superanimal_name={provided_superanimal_name!r} differs from the "
                    f"recommended value for {model_name!r}: "
                    f"{recommended_superanimal_name!r}.",
                    stacklevel=2,
                )

            from deeplabcut.pose_estimation_pytorch.modelzoo.fmpose_3d.inference import (
                _video_inference_fmpose3d,
            )

            return _video_inference_fmpose3d(
                video_paths=videos,
                model_name=model_name,
                max_individuals=max_individuals,
                pcutoff=pcutoff,
                batch_size=batch_size,
                dest_folder=dest_folder,
                device=device,
                create_labeled_video=create_labeled_video,
                cropping=cropping,
                include_3d_in_return=fmpose_return_3d,
            )

        if model_name == MOUSELITE_MODEL_NAME:
            from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite.inference import (
                _video_inference_mouselite,
            )

            return _video_inference_mouselite(
                videos,
                superanimal_name,
                max_individuals=max_individuals,
                pcutoff=pcutoff,
                batch_size=batch_size,
                cropping=cropping,
                dest_folder=dest_folder,
                detector_name=detector_name,
                video_adapt=video_adapt,
                customized_pose_checkpoint=customized_pose_checkpoint,
                plot_bboxes=plot_bboxes,
                bboxes_pcutoff=bbox_threshold,
                create_labeled_video=create_labeled_video,
                device=device,
            )

        torchvision_detector_name = None
        if superanimal_name != "superanimal_humanbody" and detector_name is None:
            raise ValueError("You have to specify a detector_name when using the Pytorch framework.")
        elif superanimal_name == "superanimal_humanbody":
            if detector_name:
                torchvision_detector_name = detector_name
            else:
                torchvision_detector_name = "fasterrcnn_mobilenet_v3_large_fpn"

        from deeplabcut.pose_estimation_pytorch.modelzoo.inference import (
            _video_inference_superanimal,
        )

        if customized_model_config is not None:
            config = PoseConfig.from_any(customized_model_config)
        else:
            config = PoseConfig.build_for_superanimal_inference(
                super_animal=superanimal_name,
                model_name=model_name,
                detector_name=(detector_name if superanimal_name != "superanimal_humanbody" else None),
                max_individuals=max_individuals,
                device=device,
            )

        pose_model_path = customized_pose_checkpoint
        if pose_model_path is None:
            pose_model_path = get_super_animal_snapshot_path(
                dataset=superanimal_name,
                model_name=model_name,
            )

        detector_path = customized_detector_checkpoint
        if detector_path is None and superanimal_name != "superanimal_humanbody":
            detector_path = get_super_animal_snapshot_path(
                dataset=superanimal_name,
                model_name=detector_name,
            )

        dlc_scorer = get_super_animal_scorer(
            superanimal_name, pose_model_path, detector_path, torchvision_detector_name
        )

        output_suffix = "_before_adapt"

        if video_adapt:
            # the users can pass in many videos. For now, we only use one video for
            # video adaptation. As reported in Ye et al. 2024, one video should be
            # sufficient for video adaptation.
            video_path = Path(videos[0])
            print(f"Using {video_path} for video adaptation training")

            # video inference to get pseudo label
            _video_inference_superanimal(
                [str(video_path)],
                superanimal_name,
                model_cfg=config,
                model_snapshot_path=pose_model_path,
                detector_snapshot_path=detector_path,
                max_individuals=max_individuals,
                pcutoff=pcutoff,
                batch_size=batch_size,
                detector_batch_size=detector_batch_size,
                cropping=cropping,
                dest_folder=dest_folder,
                output_suffix=output_suffix,
                plot_bboxes=plot_bboxes,
                bboxes_pcutoff=bbox_threshold,
                create_labeled_video=create_labeled_video,
                torchvision_detector_name=torchvision_detector_name,
            )

            # we prepare the pseudo dataset in the same folder of the target video
            pseudo_dataset_folder = video_path.with_name(f"pseudo_{video_path.stem}")
            pseudo_dataset_folder.mkdir(exist_ok=True, parents=True)
            model_folder = pseudo_dataset_folder / "checkpoints"
            model_folder.mkdir(exist_ok=True, parents=True)

            image_folder = pseudo_dataset_folder / "images"
            if image_folder.exists():
                print(f"{image_folder} exists, skipping the frame extraction")
            else:
                image_folder.mkdir(exist_ok=True, parents=True)
                print(f"Video frames being extracted to {image_folder} for video adaptation.")
                video_to_frames(video_path, pseudo_dataset_folder, cropping=cropping)

            anno_folder = pseudo_dataset_folder / "annotations"
            if (anno_folder / "train.json").exists() and (anno_folder / "test.json").exists():
                print(
                    f"{anno_folder} exists, skipping the annotation construction. "
                    f"Delete the folder if you want to re-construct pseudo annotations"
                )
            else:
                anno_folder.mkdir(exist_ok=True, parents=True)

                if dest_folder is None:
                    pseudo_anno_dir = video_path.parent
                else:
                    pseudo_anno_dir = Path(dest_folder)

                pseudo_anno_name = f"{video_path.stem}_{dlc_scorer}_before_adapt.json"
                with (pseudo_anno_dir / pseudo_anno_name).open() as f:
                    predictions = json.load(f)

                # make sure we tune parameters inside this function such as pseudo
                # threshold etc.
                print(f"Constructing pseudo dataset at {pseudo_dataset_folder}")
                dlc3predictions_2_annotation_from_video(
                    predictions,
                    pseudo_dataset_folder,
                    config["metadata"]["bodyparts"],
                    superanimal_name,
                    pose_threshold=pseudo_threshold,
                    bbox_threshold=bbox_threshold,
                )

            model_snapshot_prefix = f"snapshot-{model_name}"
            config["runner"]["snapshot_prefix"] = model_snapshot_prefix

            if superanimal_name != "superanimal_humanbody":
                detector_snapshot_prefix = f"snapshot-{detector_name}"
                config["detector"]["runner"]["snapshot_prefix"] = detector_snapshot_prefix

            # the model config's parameters need to be updated for adaptation training
            model_config_path = model_folder / "pytorch_config.yaml"
            config.to_yaml(model_config_path, overwrite=True)

            # get the current epoch of the pose model
            current_pose_epoch = get_checkpoint_epoch(pose_model_path)
            # update the checkpoint path with the current epoch, if the checkpoint
            # does not exist, use the best checkpoint
            adapted_pose_checkpoint = model_folder / f"{model_snapshot_prefix}-{current_pose_epoch + pose_epochs:03}.pt"
            if not Path(adapted_pose_checkpoint).exists():
                adapted_pose_checkpoint = (
                    model_folder / f"{model_snapshot_prefix}-best-{current_pose_epoch + pose_epochs:03}.pt"
                )

            if superanimal_name != "superanimal_humanbody":
                current_detector_epoch = get_checkpoint_epoch(detector_path)
                adapted_detector_checkpoint = (
                    model_folder / f"{detector_snapshot_prefix}-{current_detector_epoch + detector_epochs:03}.pt"
                )
                if not Path(adapted_detector_checkpoint).exists():
                    adapted_detector_checkpoint = (
                        model_folder
                        / f"{detector_snapshot_prefix}-best-{current_detector_epoch + detector_epochs:03}.pt"
                    )

            if (
                superanimal_name == "superanimal_humanbody" or adapted_detector_checkpoint.exists()
            ) and adapted_pose_checkpoint.exists():
                snapshots_msg = f"pose ({adapted_pose_checkpoint})"
                if superanimal_name != "superanimal_humanbody":
                    snapshots_msg += f" and detector ({adapted_detector_checkpoint})"
                print(
                    f"Video adaptation already ran; {snapshots_msg} already exist. "
                    "To rerun video adaptation training, delete the checkpoints or select a different "
                    "number of adaptation epochs. Continuing with the existing checkpoints."
                )
            else:
                params_msg = (
                    f"  video adaptation batch size: {video_adapt_batch_size}\n"
                    f"  (pose training) pose_epochs: {pose_epochs}\n"
                    "  (pose) save_epochs: 1\n"
                )
                if superanimal_name != "superanimal_humanbody":
                    params_msg += f"  detector_epochs: {detector_epochs}\n  detector_save_epochs: 1\n"
                print("Running video adaptation with following parameters:\n" + params_msg)

                train_file = pseudo_dataset_folder / "annotations" / "train.json"
                with train_file.open() as f:
                    temp_obj = json.load(f)

                annotations = temp_obj["annotations"]
                if len(annotations) == 0:
                    print(f"No valid predictions from {str(video_path)}. Check the quality of the video")
                    return

                if superanimal_name == "superanimal_humanbody":
                    print("Warning, with the superanimal_humanbody type, only the pose model is adapted")

                adaptation_train(
                    project_root=pseudo_dataset_folder,
                    model_folder=model_folder,
                    train_file="train.json",
                    test_file="test.json",
                    model_config_path=model_config_path,
                    device=device,
                    epochs=pose_epochs,
                    save_epochs=1,
                    detector_epochs=detector_epochs,
                    detector_save_epochs=1,
                    snapshot_path=pose_model_path,
                    detector_path=detector_path,
                    batch_size=video_adapt_batch_size,
                    detector_batch_size=video_adapt_batch_size,
                    skip_detector=(superanimal_name == "superanimal_humanbody"),
                )

            # after video adaptation, re-update the adapted checkpoint path, if the
            # checkpoint does not exist, use the best checkpoint
            adapted_pose_checkpoint = model_folder / f"{model_snapshot_prefix}-{current_pose_epoch + pose_epochs:03}.pt"
            if not Path(adapted_pose_checkpoint).exists():
                adapted_pose_checkpoint = (
                    model_folder / f"{model_snapshot_prefix}-best-{current_pose_epoch + pose_epochs:03}.pt"
                )
            pose_model_path = adapted_pose_checkpoint

            if superanimal_name != "superanimal_humanbody":
                adapted_detector_checkpoint = (
                    model_folder / f"{detector_snapshot_prefix}-{current_detector_epoch + detector_epochs:03}.pt"
                )
                if not Path(adapted_detector_checkpoint).exists():
                    adapted_detector_checkpoint = (
                        model_folder
                        / f"{detector_snapshot_prefix}-best-{current_detector_epoch + detector_epochs:03}.pt"
                    )
                detector_path = adapted_detector_checkpoint

            # Set the customized checkpoint paths and
            output_suffix = "_after_adapt"

        return _video_inference_superanimal(
            videos,
            superanimal_name,
            model_cfg=config,
            model_snapshot_path=pose_model_path,
            detector_snapshot_path=detector_path,
            max_individuals=max_individuals,
            pcutoff=pcutoff,
            batch_size=batch_size,
            detector_batch_size=detector_batch_size,
            cropping=cropping,
            dest_folder=dest_folder,
            output_suffix=output_suffix,
            plot_bboxes=plot_bboxes,
            bboxes_pcutoff=bbox_threshold,
            create_labeled_video=create_labeled_video,
            torchvision_detector_name=torchvision_detector_name,
        )
