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

import copy
import logging
import pickle
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import deeplabcut.pose_estimation_pytorch.apis.utils as utils
import deeplabcut.pose_estimation_pytorch.runners.shelving as shelving
from deeplabcut.core.config import ProjectConfig
from deeplabcut.core.deprecation import renamed_parameter
from deeplabcut.core.frame_keys import frame_key, frame_key_width, read_frame_key_width
from deeplabcut.pose_estimation_pytorch.apis.ctd import get_conditions_provider_for_video
from deeplabcut.pose_estimation_pytorch.apis.tracklets import (
    convert_detections2tracklets,
)
from deeplabcut.pose_estimation_pytorch.config.ctd_conditions import ConditionsModelConfig, ConditionsShuffleConfig
from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
from deeplabcut.pose_estimation_pytorch.data import DLCLoader
from deeplabcut.pose_estimation_pytorch.runners import (
    CTDTrackingConfig,
    DynamicCropper,
    InferenceRunner,
    TopDownDynamicCropper,
)
from deeplabcut.pose_estimation_pytorch.runners.inference import InferenceConfig
from deeplabcut.pose_estimation_pytorch.task import Task
from deeplabcut.refine_training_dataset.stitch import stitch_tracklets
from deeplabcut.utils import VideoReader, auxiliaryfunctions
from deeplabcut.utils.auxfun_videos import collect_video_paths


class VideoIterator(VideoReader):
    """A class to iterate over videos, with possible added context."""

    def __init__(
        self,
        video_path: str | Path,
        context: list[dict[str, Any]] | None = None,
        cropping: list[int] | None = None,
    ) -> None:
        super().__init__(str(video_path))
        self._context = context
        self._index = 0
        self._crop = cropping is not None
        if self._crop:
            self.set_bbox(*cropping)

    def set_crop(self, cropping: list[int] | None = None) -> None:
        """Sets the cropping parameters for the video."""
        self._crop = cropping is not None
        if self._crop:
            self.set_bbox(*cropping)
        else:
            self.set_bbox(0, 1, 0, 1, relative=True)

    def get_context(self) -> list[dict[str, Any]] | None:
        if self._context is None:
            return None

        return copy.deepcopy(self._context)

    def set_context(self, context: list[dict[str, Any]] | None) -> None:
        if context is None:
            self._context = None
            return

        self._context = copy.deepcopy(context)

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray | tuple[str, dict[str, Any]]:
        frame = self.read_frame(crop=self._crop)
        if frame is None:
            self._index = 0
            self.reset()
            raise StopIteration

        # Otherwise ValueError: At least one stride in the given numpy array is negative,
        # and tensors with negative strides are not currently supported. (You can probably
        # work around this by making a copy of your array  with array.copy().)
        frame = frame.copy()
        if self._context is None:
            self._index += 1
            return frame

        context = copy.deepcopy(self._context[self._index])
        self._index += 1
        return frame, context


class GpuTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cuda_available = torch.cuda.is_available()

    def __iter__(self):
        for obj in super().__iter__():
            if self._cuda_available:
                used = torch.cuda.memory_reserved() / 1024**2
                total = torch.cuda.get_device_properties(0).total_memory / 1024**2
                self.set_postfix({"GPU": f"{used:.1f}/{total:.1f} MiB"})
            yield obj


def video_inference(
    video: str | Path | VideoIterator,
    pose_runner: InferenceRunner,
    detector_runner: InferenceRunner | None = None,
    cropping: list[int] | None = None,
    shelf_writer: shelving.ShelfWriter | None = None,
    robust_nframes: bool = False,
    show_gpu_memory: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Runs inference on a video.

    Args:
        video: The video to analyze
        pose_runner: The pose runner to run inference with
        detector_runner: When the pose model is a top-down model, a detector runner can
            be given to obtain bounding boxes for the video. If the pose model is a
            top-down model and no detector_runner is given, the bounding boxes must
            already be set in the VideoIterator (see examples).
        cropping: Optionally, video inference can be run on a cropped version of the
            video. To do so, pass a list containing 4 elements to specify which area
            of the video should be analyzed: ``[xmin, xmax, ymin, ymax]``.
        shelf_writer: By default, data are dumped in a pickle file at the end of the
            video analysis. Passing a shelf manager writes data to disk on-the-fly
            using a "shelf" (a pickle-based, persistent, database-like object by
            default, resulting in constant memory footprint). The returned list is
            then empty.
        robust_nframes: Evaluate a video's number of frames in a robust manner. This
            option is slower (as the whole video is read frame-by-frame), but does not
            rely on metadata, hence its robustness against file corruption.
        show_gpu_memory: When true, the tqdm progress bar shows the gpu memory usage
            of the current process.

    Returns:
        Predictions for each frame in the video. If a shelf_manager is given, this list
        will be empty and the predictions will exclusively be stored in the file written
        by the shelf.

    Examples:
        Bottom-up video analysis:

            import deeplabcut.pose_estimation_pytorch as pep
            from deeplabcut.core.config import read_config_as_dict
            model_cfg = read_config_as_dict("pytorch_config.yaml")
            runner = pep.get_pose_inference_runner(model_cfg, "snapshot.pt")
            video_predictions = pep.video_inference("video.mp4", runner)

        Top-down video analysis:

            import deeplabcut.pose_estimation_pytorch as pep
            from deeplabcut.core.config import read_config_as_dict
            model_cfg = read_config_as_dict("pytorch_config.yaml")
            runner = pep.get_pose_inference_runner(model_cfg, "snapshot.pt")
            d_runner = pep.get_pose_inference_runner(model_cfg, "snapshot-detector.pt")
            video_predictions = pep.video_inference("video.mp4", runner, d_runner)


        Top-Down pose estimation with pre-computed bounding boxes:

            import numpy as np
            import deeplabcut.pose_estimation_pytorch as pep
            from deeplabcut.core.config import read_config_as_dict
            video_iterator = pep.VideoIterator("video.mp4")
            video_iterator.set_context([
                { # frame 1 context
                    "bboxes": np.array([[12, 17, 4, 5]]),  # format (x0, y0, w, h)
                },
                { # frame 1 context
                    "bboxes": np.array([[12, 17, 4, 5], [18, 92, 54, 32]]),
                },
                ...
            ])
            model_cfg = read_config_as_dict("pytorch_config.yaml")
            runner = pep.get_pose_inference_runner(model_cfg, "snapshot.pt")
            video_predictions = pep.video_inference(video_iterator, runner)
    """
    if not isinstance(video, VideoIterator):
        video = VideoIterator(str(video), cropping=cropping)
    elif cropping is not None:
        video.set_crop(cropping)

    n_frames = video.get_n_frames(robust=robust_nframes)
    vid_w, vid_h = video.dimensions
    print(f"Starting to analyze {video.video_path}")
    print(
        f"Video metadata: \n"
        f"  Overall # of frames:    {n_frames}\n"
        f"  Duration of video [s]:  {n_frames / max(1, video.fps):.2f}\n"
        f"  fps:                    {video.fps}\n"
        f"  resolution:             w={vid_w}, h={vid_h}\n"
    )

    if detector_runner is not None:
        print(f"Running detector with batch size {detector_runner.batch_size}")
        bbox_predictions = detector_runner.inference(images=GpuTqdm(video) if show_gpu_memory else tqdm(video))
        video.set_context(bbox_predictions)

    print(f"Running pose prediction with batch size {pose_runner.batch_size}")
    if shelf_writer is not None:
        shelf_writer.open()

    predictions = pose_runner.inference(
        images=GpuTqdm(video) if show_gpu_memory else tqdm(video), shelf_writer=shelf_writer
    )
    if shelf_writer is not None:
        shelf_writer.close()

    if shelf_writer is None:
        tip_url = "https://deeplabcut.github.io/DeepLabCut/docs/recipes/io.html"
        header = "#tips-on-video-re-encoding-and-preprocessing"
        reencoding_tip = (
            "This can happen if the video is corrupted. You can try to fix the issue "
            f"by re-encoding your video (tips on how to do that: {tip_url}{header})"
        )
        if len(predictions) == 0:
            logging.warning(
                f"No predictions were produced for {video.video_path}: the video could not be read. {reencoding_tip}"
            )
        elif len(predictions) != n_frames:
            logging.warning(
                f"The video metadata indicates that there are {n_frames} frames in "
                f"the video, but only {len(predictions)} were able to be processed. "
                f"{reencoding_tip}"
            )

    return predictions


@renamed_parameter(old="videotype", new="video_extensions", since="3.0.0")
def analyze_videos(
    config: str | Path,
    videos: str | Path | list[str | Path],
    video_extensions: str | Sequence[str] | None = None,
    shuffle: int = 1,
    trainingsetindex: int = 0,
    save_as_csv: bool = False,
    in_random_order: bool = False,
    snapshot_index: int | str | None = None,
    detector_snapshot_index: int | str | None = None,
    device: str | None = None,
    destfolder: str | Path | None = None,
    batch_size: int | None = None,
    detector_batch_size: int | None = None,
    dynamic: tuple[bool, float, int] = (False, 0.5, 10),
    ctd_conditions: dict | ConditionsShuffleConfig | ConditionsModelConfig | None = None,
    ctd_tracking: bool | dict | CTDTrackingConfig = False,
    top_down_dynamic: dict | None = None,
    modelprefix: str = "",
    use_shelve: bool = False,
    robust_nframes: bool = False,
    transform: A.Compose | None = None,
    auto_track: bool | None = True,
    n_tracks: int | None = None,
    animal_names: list[str] | None = None,
    calibrate: bool = False,
    identity_only: bool | None = False,
    overwrite: bool = False,
    cropping: list[int] | None = None,
    save_as_df: bool = False,
    show_gpu_memory: bool = False,
    inference_cfg: InferenceConfig | dict | None = None,
) -> str:
    """Makes prediction based on a trained network.

    The index of the trained network is specified by parameters in the config file
    (in particular the variable 'snapshot_index').

    Frames in which no animal is detected are kept in the outputs, with placeholder
    values (-1). Videos from which no frame can be read are skipped with a warning.

    Args:
        config: full path of the config.yaml file for the project
        videos: a str (or list of strings) containing the full paths to videos for
            analysis or a path to the directory, where all the videos with same
            extension are stored.
        video_extensions: Controls how ``videos`` are filtered, based on file extension.
            File paths and directory contents are treated differently:
            - ``None`` (default): file paths are accepted as-is; directories are
              scanned for files with a recognized video extension.
            - ``str`` or ``Sequence[str]`` (e.g. ``"mp4"`` or ``["mp4", "avi"]``):
              both file paths and directory contents are filtered by the given
              extension(s).
        shuffle: An integer specifying the shuffle index of the training dataset used for
            training the network.
        trainingsetindex: Integer specifying which TrainingsetFraction to use.
        save_as_csv: For multi-animal projects and when `auto_track=True`, passed
            along to the `stitch_tracklets` method to save tracks as CSV.
        in_random_order: Whether or not to analyze videos in a random order. This is
            only relevant when specifying a video directory in `videos`.
        device: the device to use for video analysis
        destfolder: specifies the destination folder for analysis data. If ``None``,
            the path of the video is used. Note that for subsequent analysis this
            folder also needs to be passed
        snapshot_index: index (starting at 0) of the snapshot to use to analyze the
            videos. To evaluate the last one, use -1. For example if we have
                - snapshot-0.pt
                - snapshot-50.pt
                - snapshot-100.pt
                - snapshot-best.pt
            and we want to evaluate snapshot-50.pt, snapshotindex should be 1. If None,
            the snapshot index is loaded from the project configuration.
        detector_snapshot_index: (only for top-down models) index of the detector
            snapshot to use, used in the same way as ``snapshot_index``
        dynamic: (state, detection threshold, margin) triplet. If the state is true,
            then dynamic cropping will be performed. That means that if an object is
            detected (i.e. any body part > detection threshold), then object boundaries
            are computed according to the smallest/largest x position and
            smallest/largest y position of all body parts. This  window is expanded by
            the margin and from then on only the posture within this crop is analyzed
            (until the object is lost, i.e. < detection threshold). The current position
            is utilized for updating the crop window for the next frame (this is why the
            margin is important and should be set large enough given the movement of the
            animal).
        ctd_conditions: Only for CTD models. Specifies the BU model used to generate
            conditions. If None, loaded from the pytorch_config file (under
            ``"inference": "conditions"``). Accepts a raw dict or a typed
            ``ConditionsModelConfig`` / ``ConditionsShuffleConfig``. A BU model
            is required for live inference; file / path conditions not valid.
            Example: ``ctd_conditions = {"shuffle": 17, "snapshot": "snapshot-best-190.pt"}``
        ctd_tracking: Only for CTD models. Conditional top-down models can be used
            to directly track individuals. Poses from frame T are given as conditions
            for frame T+1. This also means a BU model is only needed to "initialize" the
            pose in the first frame, and for the remaining frames only the CTD model is
            needed. To configure conditional pose tracking differently, you can pass a
            CTDTrackingConfig instance.
        top_down_dynamic: Configuration for a top-down dynamic cropper. If None,
            top-down dynamic cropping is not used. Can only be used when running
            inference on a single animal. If an empty dict is given, default parameters
            are used. This is not recommended, as parameters should be customized for
            your data. Possible parameters are:
                "top_down_crop_size": tuple[int, int]
                    The (width, height) to resize the crop to. If not specified, will
                    be loaded from the `pytorch_cfg.yaml` for your top-down model. If
                    your model is not a top-down model, must be given.
                "patch_counts": tuple[int, int] (default: (3, 2))
                    The number of patches along the (width, height) of the images when
                    no crop is found.
                "patch_overlap": int (default: 50)
                    The amount of overlapping pixels between adjacent patches.
                "min_bbox_size": tuple[int, int] (default: (50, 50))
                    The minimum (width, height) for a detected bounding box.
                "threshold": float (default: 0.6)
                    The threshold score for bodyparts above which an individual is
                    considered to be detected.
                "margin": int (default: 25)
                    The margin to add around keypoints when generating bounding boxes.
                "min_hq_keypoints": int (default: 2)
                    The minimum number of keypoints above the threshold required for the
                    individual to be considered detected and a bbox to be computed.
                "bbox_from_hq": bool (default: False)
                    If True, only keypoints above the score threshold will be used to
                    compute the bounding boxes.
        modelprefix: directory containing the deeplabcut models to use when evaluating
            the network. By default, they are assumed to exist in the project folder.
        batch_size: the batch size to use for inference. Takes the value from the
            project config as a default.
        detector_batch_size: the batch size to use for detector inference. Takes the
            value from the project config as a default.
        transform: Optional custom transforms to apply to the video
        overwrite: Re-analyze videos for which prediction files already exist. When
            ``True`` and ``auto_track`` is enabled, existing tracklet files are also
            regenerated.
        use_shelve: By default, data are dumped in a pickle file at the end of the video
            analysis. Otherwise, data are written to disk on the fly using a "shelf";
            i.e., a pickle-based, persistent, database-like object by default, resulting
            in constant memory footprint.
        robust_nframes: Evaluate a video's number of frames in a robust manner. This
            option is slower (as the whole video is read frame-by-frame), but does not
            rely on metadata, hence its robustness against file corruption.
        auto_track: By default, tracking and stitching are automatically performed,
            producing the final h5 data file. This is equivalent to the behavior for
            single-animal projects.

            If ``False``, one must run ``convert_detections2tracklets`` and
            ``stitch_tracklets`` afterwards, in order to obtain the h5 file.
        n_tracks: Number of tracks to reconstruct. By default, taken as the number of
            individuals defined in the config.yaml. Another number can be passed if the
            number of animals in the video is different from the number of animals the
            model was trained on.
        animal_names: If you want the names given to individuals in the labeled data
            file, you can specify those names as a list here. If given and `n_tracks`
            is None, `n_tracks` will be set to `len(animal_names)`. If `n_tracks` is not
            None, then it must be equal to `len(animal_names)`. If it is not given, then
            `animal_names` will be loaded from the `individuals` in the project
            `config.yaml` file.
        identity_only: sub-call for auto_track. If ``True`` and animal identity was
            learned by the model, assembly and tracking rely exclusively on identity
            prediction.
        cropping: List of cropping coordinates as [x1, x2, y1, y2]. Note that the same
            cropping parameters will then be used for all videos. If different video
            crops are desired, run ``analyze_videos`` on individual videos with the
            corresponding cropping coordinates.
        save_as_df: Cannot be used when `use_shelve` is True. Saves the video
            predictions (before tracking results) to an H5 file containing a pandas
            DataFrame. If ``save_as_csv==True`` than the full predictions will also be
            saved in a CSV file.
        show_gpu_memory: When true, the tqdm progress bar shows the gpu memory usage
            of the current process.
        inference_cfg: InferenceConfig to use
            If None, the configuration from the `pytorch_cfg.yaml` will be used

    Returns:
        The scorer used to analyze the videos
    """
    config = Path(config)
    destfolder = Path(destfolder) if destfolder is not None else None
    # Create the output folder
    _validate_destfolder(destfolder)

    # Load the project configuration
    loader = DLCLoader(
        config,
        trainset_index=trainingsetindex,
        shuffle=shuffle,
        modelprefix=modelprefix,
    )

    train_fraction = loader.project_cfg["TrainingFraction"][trainingsetindex]
    pose_cfg_path = loader.model_folder.parent / "test" / "pose_cfg.yaml"
    pose_cfg = auxiliaryfunctions.read_plainconfig(pose_cfg_path)

    snapshot_index, detector_snapshot_index = utils.parse_snapshot_index_for_analysis(
        loader.project_cfg,
        loader.model_cfg,
        snapshot_index,
        detector_snapshot_index,
    )

    if cropping is None and loader.project_cfg.get("cropping", False):
        cropping = (
            loader.project_cfg["x1"],
            loader.project_cfg["x2"],
            loader.project_cfg["y1"],
            loader.project_cfg["y2"],
        )

    # Get general project parameters
    multi_animal = loader.project_cfg["multianimalproject"]
    bodyparts = loader.model_cfg["metadata"]["bodyparts"]
    unique_bodyparts = loader.model_cfg["metadata"]["unique_bodyparts"]
    individuals = loader.model_cfg["metadata"]["individuals"]
    max_num_animals = len(individuals)

    if device is not None:
        loader.model_cfg["device"] = device

    if batch_size is None:
        batch_size = loader.project_cfg.get("batch_size", 1)

    if not multi_animal:
        save_as_df = True
        if use_shelve:
            print(
                "The ``use_shelve`` parameter cannot be used for single animal projects. Setting ``use_shelve=False``."
            )
            use_shelve = False

    dynamic = DynamicCropper.build(*dynamic)
    if loader.pose_task != Task.BOTTOM_UP and dynamic is not None:
        print(
            "Turning off dynamic cropping. It should only be used for bottom-up "
            "pose estimation models, but you are using a top-down model. For top-down "
            "models, use the TopDownDynamicCropper with the `top_down_dynamic` arg."
        )
        dynamic = None

    if top_down_dynamic is not None:
        if loader.pose_task == Task.TOP_DOWN:
            td_cfg = loader.model_cfg["data"]["inference"].get(
                "top_down_crop",
                {"width": 256, "height": 256},
            )
            top_down_dynamic["top_down_crop_size"] = td_cfg["width"], td_cfg["height"]

        print(f"Creating a TopDownDynamicCropper with configuration {top_down_dynamic}")
        dynamic = TopDownDynamicCropper(**top_down_dynamic)

    snapshot = utils.get_model_snapshots(snapshot_index, loader.model_folder, loader.pose_task)[0]

    cond_provider = None
    if loader.pose_task == Task.COND_TOP_DOWN:
        ctd_conditions = loader.model_cfg.inference.conditions if ctd_conditions is None else ctd_conditions
        if ctd_conditions is None:
            raise ValueError("CTD conditions are required for video analysis with cond-top-down models")
        cond_provider = ConditionsModelConfig.resolve_from_conditions(ctd_conditions, config=config)

    if isinstance(ctd_tracking, dict):
        # FIXME(niels) - add video FPS setting
        ctd_tracking = CTDTrackingConfig.build(ctd_tracking)

    print(f"Analyzing videos with {snapshot.path}")
    pose_runner = utils.get_pose_inference_runner(
        model_config=loader.model_cfg,
        snapshot_path=snapshot.path,
        max_individuals=max_num_animals,
        batch_size=batch_size,
        transform=transform,
        dynamic=dynamic,
        cond_provider=cond_provider,
        ctd_tracking=ctd_tracking,
        inference_cfg=inference_cfg,
    )

    detector_runner = None
    _detector_path, detector_snapshot = None, None
    if loader.pose_task == Task.TOP_DOWN and dynamic is None:
        if detector_snapshot_index is None:
            raise ValueError(
                "Cannot run videos analysis for top-down models without a detector "
                "snapshot! Please specify your desired detector_snapshotindex in your "
                "project's configuration file."
            )

        if detector_batch_size is None:
            detector_batch_size = loader.project_cfg.get("detector_batch_size", 1)

        detector_snapshot = utils.get_model_snapshots(detector_snapshot_index, loader.model_folder, Task.DETECT)[0]
        print(f"  -> Using detector {detector_snapshot.path}")
        detector_runner = utils.get_detector_inference_runner(
            model_config=loader.model_cfg,
            snapshot_path=detector_snapshot.path,
            max_individuals=max_num_animals,
            batch_size=detector_batch_size,
            inference_cfg=inference_cfg,
        )

    dlc_scorer = loader.scorer(snapshot, detector_snapshot)
    print(f"Using scorer: {dlc_scorer}")

    # Reading video and init variables
    videos = collect_video_paths(videos, extensions=video_extensions, shuffle=in_random_order)
    h5_files_created = False  # Track if any .h5 files were created
    # Videos left without a result: unreadable, no detections, or no stitched tracks
    skipped_videos = []

    for video in videos:
        if destfolder is None:
            output_path = video.parent
        else:
            output_path = Path(destfolder)

        output_prefix = video.stem + dlc_scorer
        output_pkl = output_path / f"{output_prefix}_full.pickle"

        video_iterator = VideoIterator(video, cropping=cropping)

        # Check if BU model pose predictions exist so the model does not need to be run
        if loader.pose_task == Task.COND_TOP_DOWN:
            vid_cond_provider = get_conditions_provider_for_video(cond_provider, video)
            if vid_cond_provider is not None:
                video_cond = vid_cond_provider.load_conditions()
                video_iterator.set_context([dict(cond_kpts=c) for c in video_cond])

        shelf_writer = None
        if use_shelve:
            shelf_writer = shelving.ShelfWriter(
                pose_cfg=pose_cfg,
                filepath=output_pkl,
                num_frames=video_iterator.get_n_frames(robust=robust_nframes),
                flag="n" if overwrite else "c",
            )

        existing_format = auxiliaryfunctions.full_data_format(output_pkl)

        if not overwrite and existing_format is not None:
            print(f"Video {video} already analyzed at {output_pkl}!")
        else:
            if existing_format is not None and bool(existing_format) != bool(use_shelve):
                print(f"Replacing the existing full data at {output_pkl}.")
                auxiliaryfunctions.remove_full_data(output_pkl)

            runtime = [time.time()]
            predictions = video_inference(
                video=video_iterator,
                pose_runner=pose_runner,
                detector_runner=detector_runner,
                shelf_writer=shelf_writer,
                robust_nframes=robust_nframes,
                show_gpu_memory=show_gpu_memory,
            )
            runtime.append(time.time())

            num_predicted = len(predictions) if shelf_writer is None else shelf_writer.frames_written
            if num_predicted == 0:
                logging.warning(f"Skipping {video}: no frames could be read, so no results are written.")
                skipped_videos.append(video)
                continue

            metadata = _generate_metadata(
                cfg=loader.project_cfg,
                pytorch_config=loader.model_cfg,
                dlc_scorer=dlc_scorer,
                train_fraction=train_fraction,
                batch_size=batch_size,
                cropping=cropping,
                runtime=(runtime[0], runtime[1]),
                video=video_iterator,
                robust_nframes=robust_nframes,
            )

            with (output_path / f"{output_prefix}_meta.pickle").open("wb") as f:
                pickle.dump(metadata, f, pickle.HIGHEST_PROTOCOL)

            if use_shelve and save_as_df:
                print("Can't ``save_as_df`` as ``use_shelve=True``. Skipping.")

            if not use_shelve:
                output_data = _generate_output_data(pose_cfg, predictions)
                with Path(output_pkl).open("wb") as f:
                    pickle.dump(output_data, f, pickle.HIGHEST_PROTOCOL)

                if save_as_df:
                    create_df_from_prediction(
                        predictions=predictions,
                        multi_animal=multi_animal,
                        model_cfg=loader.model_cfg,
                        dlc_scorer=dlc_scorer,
                        output_path=output_path,
                        output_prefix=output_prefix,
                        save_as_csv=save_as_csv,
                    )
                    h5_files_created = True  # .h5 file was created

            if multi_animal:
                assemblies_path = output_path / f"{output_prefix}_assemblies.pickle"
                num_assemblies = _generate_assemblies_file(
                    full_data_path=output_pkl,
                    output_path=assemblies_path,
                    num_bodyparts=len(bodyparts),
                    num_unique_bodyparts=len(unique_bodyparts),
                )

                # when running CTD tracking, don't auto-track as CTD did the tracking
                # for us!
                if ctd_tracking:
                    ctd_predictions = []
                    with auxiliaryfunctions.open_full_data(output_pkl) as full_data:
                        full_data_meta = full_data["metadata"]

                        num_frames = full_data_meta["nframes"]
                        str_width = read_frame_key_width(full_data)

                        for i in range(num_frames):
                            frame_data = full_data.get(frame_key(i, str_width))
                            if frame_data is None:
                                pose = np.full((len(individuals), len(bodyparts), 3), np.nan)
                                ctd_predictions.append(dict(bodyparts=pose))
                                continue

                            # there can't be unique bodyparts for CTD models
                            #   -> so coords has shape (num_bodyparts, num_idv, _)
                            coords = np.stack(frame_data["coordinates"][0], axis=0)
                            scores = np.stack(frame_data["confidence"], axis=0)
                            pose = np.concatenate([coords, scores], axis=-1)

                            # transpose to (num_idv, num_bodyparts, _)
                            pose = pose.transpose((1, 0, 2))

                            # add poses to the predictions
                            ctd_predictions.append(dict(bodyparts=pose))

                    create_df_from_prediction(
                        predictions=ctd_predictions,
                        multi_animal=multi_animal,
                        model_cfg=loader.model_cfg,
                        dlc_scorer=dlc_scorer,
                        output_path=output_path,
                        output_prefix=output_prefix + "_ctd",
                        save_as_csv=save_as_csv,
                    )
                    h5_files_created = True  # .h5 file was created for CTD tracking

                elif auto_track:
                    # Stitching needs at least one detected assembly to work with.
                    # Frames without detections only hold rows padded with -1,
                    # which are not counted, so a video in which no animal was
                    # ever detected yields 0.
                    if num_assemblies == 0:
                        skipped_videos.append(video)
                        logging.warning(
                            f"No animals were detected in {video}, so there is "
                            "nothing to track: skipping tracklet stitching. The pose "
                            f"predictions are still available in {output_pkl}."
                        )
                    else:
                        convert_detections2tracklets(
                            config=config,
                            videos=str(video),
                            video_extensions=video_extensions,
                            shuffle=shuffle,
                            trainingsetindex=trainingsetindex,
                            overwrite=overwrite,
                            identity_only=identity_only,
                            destfolder=str(output_path),
                            snapshot_index=snapshot_index,
                            detector_snapshot_index=detector_snapshot_index,
                        )
                        written_videos = stitch_tracklets(
                            config,
                            [str(video)],
                            video_extensions,
                            shuffle,
                            trainingsetindex,
                            n_tracks=n_tracks,
                            animal_names=animal_names,
                            destfolder=str(output_path),
                            save_as_csv=save_as_csv,
                            snapshot_index=snapshot_index,
                            detector_snapshot_index=detector_snapshot_index,
                        )
                        if written_videos:
                            h5_files_created = True
                        else:
                            skipped_videos.append(video)
                            logging.warning(
                                f"Tracklet stitching produced no tracks for {video}, so no "
                                "tracking file was written; see the warning above. "
                                f"The pose predictions are still available in {output_pkl}."
                            )

    if h5_files_created:
        print(
            "The videos are analyzed. Now your research can truly start!\n"
            "You can create labeled videos with 'create_labeled_video'.\n"
            "If the tracking is not satisfactory for some videos, consider expanding the "
            "training set. You can use the function 'extract_outlier_frames' to extract a "
            "few representative outlier frames.\n"
        )
    elif not skipped_videos:
        print(
            "No .h5 files were created during video analysis. Please check your code and "
            "ensure that the video inference and output generation are correct.\n"
        )

    if skipped_videos:
        logging.warning(
            f"{len(skipped_videos)} of {len(videos)} video(s) could not be fully processed: "
            f"{', '.join(str(v) for v in skipped_videos)}. See the warning for each video "
            "above. Possible reasons: no frames could be read (re-encoding may help, see "
            "https://deeplabcut.github.io/DeepLabCut/docs/recipes/io.html"
            "#tips-on-video-re-encoding-and-preprocessing), no animal was detected, or "
            "tracklet stitching produced no tracks (e.g. all tracklets are shorter than "
            "``min_length``). Pose predictions, if any, are still available in the "
            "``_full.pickle`` files."
        )

    return dlc_scorer


def create_df_from_prediction(
    predictions: list[dict[str, np.ndarray]],
    dlc_scorer: str,
    multi_animal: bool,
    model_cfg: dict,
    output_path: str | Path,
    output_prefix: str | Path,
    save_as_csv: bool = False,
) -> pd.DataFrame:
    if not predictions:
        raise ValueError("Cannot create a results DataFrame from an empty predictions list.")

    output_h5 = Path(output_path) / f"{output_prefix}.h5"
    output_pkl = Path(output_path) / f"{output_prefix}_full.pickle"

    bodyparts = model_cfg["metadata"]["bodyparts"]
    unique_bodyparts = model_cfg["metadata"]["unique_bodyparts"]
    individuals = model_cfg["metadata"]["individuals"]
    n_individuals = len(individuals)

    pred_bodyparts = np.stack([p["bodyparts"][..., :3] for p in predictions])
    pred_unique_bodyparts = None
    if "unique_bodyparts" in predictions[0]:
        pred_unique_bodyparts = np.stack([p["unique_bodyparts"] for p in predictions])

    print(f"Saving results in {output_h5} and {output_pkl}")
    coords = ["x", "y", "likelihood"]
    cols = [[dlc_scorer], bodyparts, coords]
    cols_names = ["scorer", "bodyparts", "coords"]

    if multi_animal:
        cols.insert(1, individuals)
        cols_names.insert(1, "individuals")

    results_df_index = pd.MultiIndex.from_product(cols, names=cols_names)

    pred_bodyparts = pred_bodyparts[:, :n_individuals]
    df = pd.DataFrame(
        pred_bodyparts.reshape((len(pred_bodyparts), -1)),
        columns=results_df_index,
        index=range(len(pred_bodyparts)),
    )
    if pred_unique_bodyparts is not None:
        unique_columns = [dlc_scorer], ["single"], unique_bodyparts, coords
        df_u = pd.DataFrame(
            pred_unique_bodyparts.reshape((len(pred_unique_bodyparts), -1)),
            columns=pd.MultiIndex.from_product(unique_columns, names=cols_names),
            index=range(len(pred_unique_bodyparts)),
        )
        df = df.join(df_u, how="outer")

    df.to_hdf(output_h5, key="df_with_missing", format="table", mode="w")
    if save_as_csv:
        df.to_csv(output_h5.with_suffix(".csv"))
    return df


def _generate_assemblies_file(
    full_data_path: Path,
    output_path: Path,
    num_bodyparts: int,
    num_unique_bodyparts: int,
) -> int:
    """Generates the assemblies file from predictions.

    Returns:
        The total number of detected assemblies across all frames. Rows padded with
        -1 for frames without detections are not counted (for identity models they
        are still written to the file), so this is 0 when no animal was detected
        anywhere in the video.
    """
    assemblies = dict(single=dict())
    num_assemblies = 0
    with auxiliaryfunctions.open_full_data(full_data_path) as data:
        num_frames = data["metadata"]["nframes"]
        str_width = read_frame_key_width(data)

        for frame_index in range(num_frames):
            predictions = data[frame_key(frame_index, str_width)]

            keypoint_preds = predictions["coordinates"][0]
            keypoint_scores = predictions["confidence"]

            bpts = np.stack(keypoint_preds[:num_bodyparts])
            scores = np.stack(keypoint_scores[:num_bodyparts])
            preds = np.concatenate([bpts, scores], axis=-1)

            keypoint_id_scores = predictions.get("identity")
            if keypoint_id_scores is not None:
                keypoint_id_scores = np.stack(keypoint_id_scores[:num_bodyparts])
                keypoint_pred_ids = np.argmax(keypoint_id_scores, axis=2)
                keypoint_pred_ids = np.expand_dims(keypoint_pred_ids, axis=-1)
            else:
                num_bpts, num_preds = preds.shape[:2]
                keypoint_pred_ids = -np.ones((num_bpts, num_preds, 1))

            # reshape to (num_preds, num_bpts, 4)
            preds = np.concatenate([preds, keypoint_pred_ids], axis=-1)
            preds = preds.transpose((1, 0, 2))

            # remove all-missing predictions
            mask = ~np.all(preds < 0, axis=(1, 2))
            preds = preds[mask]

            # Padded rows of identity models survive the mask (all -1 becomes 0 through argmax).
            # So count detections from (x, y, score) only.
            num_assemblies += int(np.sum(~np.all(preds[..., :3] < 0, axis=(1, 2))))
            assemblies[frame_index] = preds

            if num_unique_bodyparts > 0:
                unique_bpts = np.stack(keypoint_preds[num_bodyparts:])
                unique_scores = np.stack(keypoint_scores[num_bodyparts:])
                unique_preds = np.concatenate([unique_bpts, unique_scores], axis=-1)
                unique_preds = unique_preds.transpose((1, 0, 2))
                assemblies["single"][frame_index] = unique_preds[0]  # single prediction

    with Path(output_path).open("wb") as file:
        pickle.dump(assemblies, file, pickle.HIGHEST_PROTOCOL)

    return num_assemblies


def _validate_destfolder(destfolder: str | None) -> None:
    """Checks that the destfolder for video analysis is valid."""
    if destfolder is not None and destfolder != "":
        output_folder = Path(destfolder)
        if not output_folder.exists():
            print(f"Creating the output folder {output_folder}")
            output_folder.mkdir(parents=True, exist_ok=True)

        assert Path(output_folder).is_dir(), f"Output folder must be a directory: you passed '{output_folder}'"


def _generate_metadata(
    cfg: ProjectConfig,
    pytorch_config: PoseConfig,
    dlc_scorer: str,
    train_fraction: int,
    batch_size: int,
    cropping: list[int] | None,
    runtime: tuple[float, float],
    video: VideoIterator,
    robust_nframes: bool = False,
) -> dict:
    w, h = video.dimensions
    if cropping is None:
        cropping_parameters = [0, w, 0, h]
    else:
        if not len(cropping) == 4:
            raise ValueError(
                f"The cropping parameters should be exactly 4 values: [x_min, x_max, y_min, y_max]. Found {cropping}"
            )
        cropping_parameters = cropping

    metadata = {
        "start": runtime[0],
        "stop": runtime[1],
        "run_duration": runtime[1] - runtime[0],
        "Scorer": dlc_scorer,
        "pytorch-config": pytorch_config.to_dict(normalize=True),
        "fps": video.fps,
        "batch_size": batch_size,
        "frame_dimensions": (w, h),
        "nframes": video.get_n_frames(robust=robust_nframes),
        "iteration (active-learning)": cfg["iteration"],
        "training set fraction": train_fraction,
        "cropping": cropping is not None,
        "cropping_parameters": cropping_parameters,
        "individuals": pytorch_config["metadata"]["individuals"],
        "bodyparts": pytorch_config["metadata"]["bodyparts"],
        "unique_bodyparts": pytorch_config["metadata"]["unique_bodyparts"],
    }
    return {"data": metadata}


def _generate_output_data(
    pose_config: dict,
    predictions: list[dict[str, np.ndarray]],
) -> dict:
    str_width = frame_key_width(len(predictions))
    output = {
        "metadata": {
            "nms radius": pose_config.get("nmsradius"),
            "minimal confidence": pose_config.get("minconfidence"),
            "sigma": pose_config.get("sigma", 1),
            "PAFgraph": pose_config.get("partaffinityfield_graph"),
            "PAFinds": pose_config.get(
                "paf_best",
                np.arange(len(pose_config.get("partaffinityfield_graph", []))),
            ),
            "all_joints": [[i] for i in range(len(pose_config["all_joints"]))],
            "all_joints_names": [pose_config["all_joints_names"][i] for i in range(len(pose_config["all_joints"]))],
            "nframes": len(predictions),
            "key_str_width": str_width,
        }
    }

    for frame_num, frame_predictions in enumerate(predictions):
        key = frame_key(frame_num, str_width)
        # shape (num_assemblies, num_bpts, 3)
        bodyparts = frame_predictions["bodyparts"]
        # shape (num_bpts, num_assemblies, 3)
        bodyparts = bodyparts.transpose((1, 0, 2))
        coordinates = [bpt[:, :2] for bpt in bodyparts]
        scores = [bpt[:, 2:3] for bpt in bodyparts]

        # full pickle has bodyparts and unique bodyparts in same array
        num_unique = 0
        if "unique_bodyparts" in frame_predictions:
            unique_bpts = frame_predictions["unique_bodyparts"].transpose((1, 0, 2))
            coordinates += [bpt[:, :2] for bpt in unique_bpts]
            scores += [bpt[:, 2:] for bpt in unique_bpts]
            num_unique = len(unique_bpts)

        output[key] = {
            "coordinates": (coordinates,),
            "confidence": scores,
            "costs": None,
        }

        if "bboxes" in frame_predictions:
            output[key]["bboxes"] = frame_predictions["bboxes"]
        if "bbox_scores" in frame_predictions:
            output[key]["bbox_scores"] = frame_predictions["bbox_scores"]

        if "identity_scores" in frame_predictions:
            # Reshape id scores from (num_assemblies, num_bpts, num_individuals)
            # to the original DLC full pickle format: (num_bpts, num_assem, num_ind)
            id_scores = frame_predictions["identity_scores"]
            id_scores = id_scores.transpose((1, 0, 2))
            output[key]["identity"] = [bpt_id_scores for bpt_id_scores in id_scores]

            if num_unique > 0:
                # needed for create_video_with_all_detections to display unique bpts
                num_assem, num_ind = id_scores.shape[1:]
                output[key]["identity"] += [-1 * np.ones((num_assem, num_ind)) for i in range(num_unique)]

    return output
