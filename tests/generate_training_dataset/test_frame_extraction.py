import os
from pathlib import Path

import numpy as np
import pytest
from skimage import io

from deeplabcut.generate_training_dataset.frame_extraction import _filter_config_videos, extract_frames
from deeplabcut.generate_training_dataset.frame_intervals import (
    assign_intervals,
    intervals_to_index,
    load_intervals,
)
from deeplabcut.utils import auxfun_videos, auxiliaryfunctions, frameselectiontools


def test_extract_frames_accepts_path_videos_list(tmp_path, monkeypatch):
    video = tmp_path / "videos" / "video.mp4"
    video.parent.mkdir()
    video.touch()

    cfg = {
        "video_sets": {
            str(video): {"crop": "0, 100, 0, 100"},
        },
        "numframes2pick": 1,
        "start": 0.0,
        "stop": 1.0,
    }

    monkeypatch.setattr(
        auxiliaryfunctions,
        "read_config",
        lambda _: cfg,
    )

    processed = []

    class FakeVideoWriter:
        def __init__(self, path):
            processed.append(path)

        def __len__(self):
            return 10

        def set_to_frame(self, index):
            pass

        def read_frame(self, crop=True):
            return np.zeros((100, 100, 3), dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(
        auxfun_videos,
        "VideoWriter",
        FakeVideoWriter,
    )

    # Isolate path filtering from frame-selection behavior.
    monkeypatch.setattr(
        frameselectiontools,
        "UniformFramescv2",
        lambda *args, **kwargs: [0],
    )

    # Avoid writing an actual PNG.
    monkeypatch.setattr(io, "imsave", lambda *args, **kwargs: None)

    result = extract_frames(
        tmp_path / "config.yaml",
        mode="automatic",
        algo="uniform",
        videos_list=[video],
        userfeedback=False,
    )

    assert processed == [str(video)]
    assert result == [False]


class TestFilterConfigVideos:
    def test_filter_config_videos_matches_path_to_string(self):
        configured = [r"C:\project\videos\video.mp4"]
        selected = [Path(r"C:\project\videos\video.mp4")]

        result = _filter_config_videos(configured, selected)

        assert result == configured
        assert isinstance(result[0], str)

    def test_filter_config_videos_matches_path_config_key(self):
        configured = [Path(r"C:\project\videos\video.mp4")]
        selected = [Path(r"C:\project\videos\video.mp4")]

        result = _filter_config_videos(configured, selected)

        assert result == configured
        assert isinstance(result[0], Path)

    def test_filter_config_videos_preserves_original_config_key(self):
        configured = [r"C:\project\videos\video.mp4"]
        selected = [Path(r"C:\project\videos\video.mp4")]

        result = _filter_config_videos(configured, selected)

        assert result[0] is configured[0]

    def test_filter_config_videos_returns_all_when_selection_is_none(self):
        configured = ["video-a.mp4", "video-b.mp4"]

        assert _filter_config_videos(configured, None) == configured

    def test_filter_config_videos_raises_for_nonmatching_selection(self):
        configured = ["video-a.mp4"]
        selected = [Path("video-b.mp4")]

        with pytest.raises(ValueError):
            _filter_config_videos(configured, selected)

    @pytest.mark.skipif(os.name != "nt", reason="Windows path semantics")
    def test_filter_config_videos_is_case_insensitive_on_windows(self):
        configured = [r"C:\Project\Videos\VIDEO.MP4"]
        selected = [Path(r"c:\project\videos\video.mp4")]

        assert _filter_config_videos(configured, selected) == configured

    def test_filter_config_videos_matches_string_to_path(self):
        configured = [Path(r"C:\project\videos\video.mp4")]
        selected = [r"C:\project\videos\video.mp4"]

        result = _filter_config_videos(configured, selected)

        assert result == configured
        assert isinstance(result[0], Path)

    def test_filter_config_videos_raises_for_empty_selection(self):
        with pytest.raises(ValueError, match="None of the selected videos matched"):
            _filter_config_videos(["video-a.mp4"], [])


def test_extract_frames_match_reads_3d_config(valid_project, tmp_path):
    """Regression test for #3585: mode="match" must read the 3D config without 2D validation."""
    from deeplabcut.create_project.new_3d import create_new_project_3d

    config_3d = create_new_project_3d("trial", "tester", num_cameras=2, working_directory=str(tmp_path / "3d"))

    extract_frames(str(valid_project / "config.yaml"), mode="match", config3d=config_3d, userfeedback=False)


def test_intervals_to_index_converts_merges_and_clips():
    # 10 fps, 100 frames: (1.0, 1.5) -> 10..14, overlapping (1.2, 2.0) -> 12..19, (9.5, 20) clipped to 95..99
    index = intervals_to_index([(1.0, 1.5), (1.2, 2.0), (9.5, 20.0)], fps=10, nframes=100)
    np.testing.assert_array_equal(index, np.r_[10:20, 95:100])

    np.testing.assert_array_equal(intervals_to_index([(0, 5)], fps=30, nframes=100, unit="frames"), np.arange(5))
    np.testing.assert_array_equal(
        intervals_to_index([(0, 500)], fps=10, nframes=100, unit="milliseconds"), np.arange(5)
    )
    np.testing.assert_array_equal(intervals_to_index([(0, 1)], fps=10, nframes=100, step=3), [0, 3, 6, 9])


def test_intervals_to_index_merges_before_step():
    # Overlapping or adjacent intervals with the same union must give the same frames.
    expected = np.arange(0, 100, 10)
    for ranges in ([(0, 100)], [(0, 100), (1, 100)], [(0, 50), (50, 100)], [(50, 100), (0, 60)]):
        np.testing.assert_array_equal(intervals_to_index(ranges, fps=10, nframes=100, unit="frames", step=10), expected)


def test_intervals_to_index_start_inclusive_end_exclusive():
    # 30 fps: frames at 0.1 s (frame 3) and 0.2 s (frame 6); float noise must not add or drop a frame.
    np.testing.assert_array_equal(intervals_to_index([(0.1, 0.2)], fps=30, nframes=100), [3, 4, 5])
    # A start between two frames rounds up to the next frame.
    np.testing.assert_array_equal(intervals_to_index([(0.05, 0.2)], fps=10, nframes=100), [1])


def test_intervals_to_index_warns_when_clipping():
    with pytest.warns(UserWarning, match="clipping"):
        assert intervals_to_index([(20.0, 30.0)], fps=10, nframes=100).size == 0


@pytest.mark.parametrize(
    "intervals",
    [{"v.mp4": [(2.0, 1.0)]}, {"v.mp4": [(1.0, 1.0)]}, {"v.mp4": [("a", 1.0)]}],
)
def test_load_intervals_rejects_invalid(intervals):
    with pytest.raises(ValueError, match="Invalid intervals"):
        load_intervals(intervals)


@pytest.mark.parametrize(
    "intervals, match",
    [
        ({"v.mp4": [(0.0, float("inf"))]}, "finite"),
        ({}, "No intervals"),
        ({"v.mp4": [1.0, 2.0]}, "pairs"),
        ({"v.mp4": [(1.0, 2.0, 3.0)]}, "pairs"),
    ],
)
def test_load_intervals_rejects_bad_input(intervals, match):
    with pytest.raises(ValueError, match=match):
        load_intervals(intervals)


def test_load_intervals_rejects_missing_video_name(tmp_path):
    csv = tmp_path / "trials.csv"
    csv.write_text("video,start,end\nv.mp4,0,1\n,2,3\n")
    with pytest.raises(ValueError, match="missing a video name|missing video name"):
        load_intervals(csv)


@pytest.mark.parametrize("name", [None, float("nan"), "", " "])
def test_load_intervals_rejects_missing_dict_key(name):
    with pytest.raises(ValueError, match="missing video name"):
        load_intervals({name: [(0, 1)], "v.mp4": [(2, 3)]})


def test_load_intervals_rejects_empty_video_list():
    with pytest.raises(ValueError, match="No intervals given for 'a.mp4'"):
        load_intervals({"a.mp4": [], "b.mp4": [(1, 2)]})


def test_load_intervals_csv_keeps_video_names_as_text(tmp_path):
    csv = tmp_path / "trials.csv"
    csv.write_text("video,start,end\n001,0,1\n")
    assert load_intervals(csv) == {"001": [(0, 1)]}


def test_intervals_to_index_rejects_unknown_unit():
    with pytest.raises(ValueError, match="intervals_unit"):
        intervals_to_index([(0, 1)], fps=10, nframes=100, unit="s")


def test_load_intervals_from_csv_dataframe_and_dict(tmp_path):
    import pandas as pd

    csv = tmp_path / "trials.csv"
    csv.write_text("video,start,end\nvideo1.mp4,12.0,45.5\nvideo1.mp4,80.0,112.3\nvideo2,5.2,40.0\n")
    expected = {"video1.mp4": [(12.0, 45.5), (80.0, 112.3)], "video2": [(5.2, 40.0)]}

    assert load_intervals(csv) == expected
    assert load_intervals(pd.read_csv(csv)) == expected
    assert load_intervals({Path("video1.mp4"): [(12.0, 45.5), (80.0, 112.3)], "video2": [(5.2, 40.0)]}) == expected

    with pytest.raises(ValueError, match="missing columns"):
        load_intervals(pd.DataFrame({"video": ["v.mp4"], "start": [0.0]}))


def test_assign_intervals_matches_path_then_name_then_stem():
    videos = ["/data/a/video1.mp4", "/data/b/video1.mp4", "/data/video2.avi"]
    intervals = {"/data/b/video1.mp4": [(0, 1)], "video2": [(2, 3)]}

    assert assign_intervals(videos, videos[1:], intervals) == {
        "/data/b/video1.mp4": [(0, 1)],
        "/data/video2.avi": [(2, 3)],
    }


def test_assign_intervals_matches_dotted_stem():
    videos = ["/data/mouse.day1.mp4", "/data/mouse.day2.mp4"]
    with pytest.warns(UserWarning, match="mouse.day2"):
        assigned = assign_intervals(videos, videos, {"mouse.day1": [(0, 1)]})
    assert assigned == {"/data/mouse.day1.mp4": [(0, 1)]}


def test_assign_intervals_prefers_name_over_stem():
    # "a.mp4" names the first video and is the stem of the second: the name wins.
    videos = ["/data/a.mp4", "/data/a.mp4.avi"]
    assert assign_intervals(videos, videos[:1], {"a.mp4": [(0, 1)]}) == {"/data/a.mp4": [(0, 1)]}


def test_assign_intervals_rejects_when_nothing_matches_selection():
    videos = ["/data/video1.mp4", "/data/video2.mp4"]
    with pytest.raises(ValueError, match="None of the interval videos"):
        assign_intervals(videos, videos[1:], {"video1.mp4": [(0, 1)]})
    with pytest.raises(ValueError, match="None of the interval videos"):
        assign_intervals(videos, videos, {"typo.mp4": [(0, 1)]})


def test_assign_intervals_rejects_ambiguous_names():
    videos = ["/data/a/video1.mp4", "/data/b/video1.mp4"]
    with pytest.raises(ValueError, match="match several videos"):
        assign_intervals(videos, videos, {"video1.mp4": [(0, 1)]})
    with pytest.raises(ValueError, match="same video"):
        assign_intervals(videos[:1], videos[:1], {"video1.mp4": [(0, 1)], "/data/a/video1.mp4": [(2, 3)]})


def test_assign_intervals_warns_about_unmatched_and_unlisted():
    videos = ["/data/video1.mp4", "/data/video2.mp4"]
    with pytest.warns(UserWarning) as record:
        assigned = assign_intervals(videos, videos, {"video1.mp4": [(0, 1)], "typo.mp4": [(0, 1)]})
    assert assigned == {"/data/video1.mp4": [(0, 1)]}
    messages = " ".join(str(w.message) for w in record)
    assert "typo.mp4" in messages
    assert "/data/video2.mp4" in messages


def test_crop_frame_indices_includes_start_and_excludes_stop():
    np.testing.assert_array_equal(frameselectiontools._crop_frame_indices([0, 5, 9, 10, 12], 5, 10), [5, 9])


@pytest.mark.parametrize("algo", ["uniform", "kmeans"])
def test_selectors_stay_inside_index(algo):
    class FakeCap:
        fps = 10

        def __len__(self):
            return 100

        def set_to_frame(self, i):
            self.i = i

        def read_frame(self, crop=False):
            return np.full((8, 8, 3), self.i % 255, dtype=np.uint8)

        @property
        def dimensions(self):
            return 8, 8

    index = np.r_[0:10, 50:60]
    if algo == "uniform":
        picked = frameselectiontools.UniformFramescv2(FakeCap(), 5, 0, 1, Index=index)
    else:
        picked = frameselectiontools.KmeansbasedFrameselectioncv2(FakeCap(), 5, 0, 1, Index=index, resizewidth=8)
    assert len(picked) == 5
    assert set(picked) <= set(index.tolist())


def _write_test_video(path, nframes=100, fps=10):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 32))
    for i in range(nframes):
        writer.write(np.full((32, 32, 3), (i * 2) % 256, dtype=np.uint8))
    writer.release()


@pytest.mark.parametrize("algo", ["uniform", "kmeans"])
def test_extract_frames_with_intervals(tmp_path, monkeypatch, algo):
    """Frames come only from a video's intervals; unlisted videos fall back to start/stop."""
    videos = [tmp_path / "videos" / "trials.avi", tmp_path / "videos" / "other.avi"]
    videos[0].parent.mkdir()
    for video in videos:
        _write_test_video(video)

    cfg = {
        "video_sets": {str(video): {"crop": "0, 32, 0, 32"} for video in videos},
        "numframes2pick": 5,
        "start": 0.0,
        "stop": 1.0,
    }
    monkeypatch.setattr(auxiliaryfunctions, "read_config", lambda _: cfg)

    with pytest.warns(UserWarning, match="other.avi"):
        has_failed = extract_frames(
            tmp_path / "config.yaml",
            mode="automatic",
            algo=algo,
            userfeedback=False,
            intervals={"trials.avi": [(1.0, 2.0), (5.0, 6.0)]},
        )

    assert has_failed == [False, False]
    picked = sorted(int(p.stem[3:]) for p in (tmp_path / "labeled-data" / "trials").glob("img*.png"))
    assert len(picked) == 5
    assert set(picked) <= set(range(10, 20)) | set(range(50, 60))
    assert len(list((tmp_path / "labeled-data" / "other").glob("img*.png"))) == 5


def test_extract_frames_rejects_unsupported_interval_options(tmp_path, monkeypatch):
    cfg = {"video_sets": {"v.mp4": {"crop": "0, 1, 0, 1"}}, "numframes2pick": 1, "start": 0.0, "stop": 1.0}
    monkeypatch.setattr(auxiliaryfunctions, "read_config", lambda _: cfg)
    intervals = {"v.mp4": [(0, 1)]}
    with pytest.raises(ValueError, match="opencv"):
        extract_frames(tmp_path / "config.yaml", userfeedback=False, opencv=False, intervals=intervals)
    with pytest.raises(ValueError, match="intervals_unit"):
        extract_frames(tmp_path / "config.yaml", userfeedback=False, intervals=intervals, intervals_unit="s")
    with pytest.raises(ValueError, match="mode='automatic'"):
        extract_frames(tmp_path / "config.yaml", mode="manual", intervals=intervals)
