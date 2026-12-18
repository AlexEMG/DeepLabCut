# NOTE: @C-Achard 2026-09-04 : [CLEANUP-COLLECTEDDATA-FIXTURES] two CollectedData frames are built inline below, with
# index level names "set"/"video"/"image" which is a third naming convention among the test modules that
# each build this frame themselves.
# Reuse target: the collected_data fixture in tests/utils/test_skeleton.py, once it is promoted to a shared conftest.
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from dlccore.io.labeled_data import LabeledData

import deeplabcut.pose_estimation_pytorch.data.dlcloader as dlcloader_mod
from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader


def test_to_coco_ignores_likelihood_columns(monkeypatch, tmp_path):
    fake_shape = (3, 480, 640)
    monkeypatch.setattr(
        dlcloader_mod,
        "read_image_shape_fast",
        lambda _: fake_shape,
    )

    scorer = "testscorer"
    bodyparts = ["nose", "tail"]

    index = pd.MultiIndex.from_tuples(
        [("labeled-data", "video1", "img0001.png")],
        names=["set", "video", "image"],
    )

    # Baseline dataframe: x/y only
    columns_xy = pd.MultiIndex.from_product(
        [[scorer], bodyparts, ["x", "y"]],
        names=["scorer", "bodyparts", "coords"],
    )
    df_xy = pd.DataFrame(
        [[10.0, 20.0, 30.0, 40.0]],
        index=index,
        columns=columns_xy,
    )

    # Same data, but with likelihood columns added
    columns_xyl = pd.MultiIndex.from_product(
        [[scorer], bodyparts, ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    df_xyl = pd.DataFrame(
        [[10.0, 20.0, 0.9, 30.0, 40.0, 0.8]],
        index=index,
        columns=columns_xyl,
    )

    # to_coco only needs these attributes from parameters
    params = SimpleNamespace(
        bodyparts=bodyparts,
        unique_bpts=[],
        individuals=["animal"],
    )

    baseline = DLCLoader.to_coco(tmp_path, df_xy, params)
    got = DLCLoader.to_coco(tmp_path, df_xyl, params)

    assert len(got["images"]) == len(baseline["images"]) == 1
    assert len(got["annotations"]) == len(baseline["annotations"]) == 1

    got_ann = got["annotations"][0]
    expected_ann = baseline["annotations"][0]

    assert got_ann["image_id"] == expected_ann["image_id"]
    assert got_ann["category_id"] == expected_ann["category_id"]
    assert got_ann["num_keypoints"] == expected_ann["num_keypoints"] == 2
    assert np.array_equal(got_ann["keypoints"], expected_ann["keypoints"])
    assert np.allclose(got_ann["bbox"], expected_ann["bbox"])


MULTI_FRAMES = [("labeled-data", "session", "img000.png"), ("labeled-data", "session", "img001.png")]


def _multianimal_df(individuals, bodyparts, unique_bodyparts, rows, index=None) -> pd.DataFrame:
    columns = [("me", i, b, c) for i in individuals for b in bodyparts for c in ("x", "y")]
    columns += [("me", "single", b, c) for b in unique_bodyparts for c in ("x", "y")]
    return pd.DataFrame(
        np.asarray(rows, dtype=float),
        index=pd.MultiIndex.from_tuples(MULTI_FRAMES) if index is None else index,
        columns=pd.MultiIndex.from_tuples(columns, names=["scorer", "individuals", "bodyparts", "coords"]),
    )


@pytest.fixture
def fake_image_shape(monkeypatch):
    monkeypatch.setattr(dlcloader_mod, "read_image_shape_fast", lambda _: (3, 480, 640))


def _annotations_by_individual(coco: dict, image_id: int) -> dict:
    return {ann["individual"]: ann for ann in coco["annotations"] if ann["image_id"] == image_id}


def test_to_coco_annotates_individuals_and_unique_bodyparts(fake_image_shape, tmp_path):
    df = _multianimal_df(
        ["m1", "m2"],
        ["nose", "tail"],
        ["led"],
        [[10, 11, 12, 13, 20, 21, 22, 23, 30, 31], [10, 11, 12, 13] + [np.nan] * 6],
    )
    params = SimpleNamespace(bodyparts=["nose", "tail"], unique_bpts=["led"], individuals=["m1", "m2"])

    coco = DLCLoader.to_coco(tmp_path, df, params)

    assert [category["keypoints"] for category in coco["categories"]] == [["nose", "tail"], ["led"]]
    assert [image["file_name"] for image in coco["images"]] == [str(tmp_path.joinpath(*f)) for f in MULTI_FRAMES]

    first = _annotations_by_individual(coco, image_id=1)
    assert {idv: (ann["category_id"], ann["individual_id"]) for idv, ann in first.items()} == {
        "m1": (1, 0),
        "m2": (1, 1),
        "single": (2, -1),
    }
    np.testing.assert_array_equal(first["m1"]["keypoints"], [[10, 11, 2], [12, 13, 2]])
    np.testing.assert_array_equal(first["m2"]["keypoints"], [[20, 21, 2], [22, 23, 2]])
    np.testing.assert_array_equal(first["single"]["keypoints"], [[30, 31, 2]])

    # An individual or unique bodyparts with no visible keypoint has no annotation
    assert set(_annotations_by_individual(coco, image_id=2)) == {"m1"}


def test_to_coco_matches_individuals_by_name(fake_image_shape, tmp_path):
    df = _multianimal_df(["m1", "m2"], ["nose"], [], [[10, 11, 20, 21], [np.nan] * 4])
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=[], individuals=["m2", "m1"])

    coco = DLCLoader.to_coco(tmp_path, df, params)

    first = _annotations_by_individual(coco, image_id=1)
    assert first["m2"]["individual_id"] == 0
    np.testing.assert_array_equal(first["m2"]["keypoints"], [[20, 21, 2]])
    np.testing.assert_array_equal(first["m1"]["keypoints"], [[10, 11, 2]])


def test_to_coco_takes_labels_as_the_model(fake_image_shape, tmp_path):
    df = _multianimal_df(["m1"], ["nose"], [], [[10, 11], [np.nan, np.nan]])
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=[], individuals=["m1"])

    from_df = DLCLoader.to_coco(tmp_path, df, params)
    from_labels = DLCLoader.to_coco(tmp_path, LabeledData.from_wide_df(df), params)

    assert len(from_labels["annotations"]) == len(from_df["annotations"]) == 1
    np.testing.assert_array_equal(from_labels["annotations"][0]["keypoints"], from_df["annotations"][0]["keypoints"])


def test_to_coco_resolves_a_flat_path_index(fake_image_shape, tmp_path):
    df = _multianimal_df(["m1"], ["nose"], [], [[10, 11]], index=pd.Index(["labeled-data/session/img000.png"]))
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=[], individuals=["m1"])

    coco = DLCLoader.to_coco(tmp_path, df, params)

    assert coco["images"][0]["file_name"] == str(tmp_path.joinpath(*MULTI_FRAMES[0]))


def test_to_coco_refuses_an_individual_the_labels_do_not_have(fake_image_shape, tmp_path):
    df = _multianimal_df(["m1"], ["nose"], [], [[10, 11], [np.nan, np.nan]])
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=[], individuals=["m1", "m3"])

    with pytest.raises(KeyError, match="m3"):
        DLCLoader.to_coco(tmp_path, df, params)


def test_to_coco_refuses_unique_bodyparts_the_labels_do_not_have(fake_image_shape, tmp_path):
    df = _multianimal_df(["m1"], ["nose"], [], [[10, 11], [np.nan, np.nan]])
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=["led"], individuals=["m1"])

    with pytest.raises(KeyError):
        DLCLoader.to_coco(tmp_path, df, params)


def test_to_coco_refuses_single_animal_labels_for_several_individuals(fake_image_shape, tmp_path):
    df = pd.DataFrame(
        [[10.0, 11.0]],
        index=pd.MultiIndex.from_tuples(MULTI_FRAMES[:1]),
        columns=pd.MultiIndex.from_product([["me"], ["nose"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]),
    )
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=[], individuals=["m1", "m2"])

    with pytest.raises(KeyError, match="m1"):
        DLCLoader.to_coco(tmp_path, df, params)


def test_to_coco_matches_one_individual_by_position(fake_image_shape, tmp_path):
    """Single-animal labels name dlccore's default individual; a single-animal project names its own."""
    df = pd.DataFrame(
        [[10.0, 11.0]],
        index=pd.MultiIndex.from_tuples(MULTI_FRAMES[:1]),
        columns=pd.MultiIndex.from_product([["me"], ["nose"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]),
    )
    params = SimpleNamespace(bodyparts=["nose"], unique_bpts=[], individuals=["individual_1"])

    coco = DLCLoader.to_coco(tmp_path, df, params)

    (annotation,) = coco["annotations"]
    assert (annotation["individual"], annotation["individual_id"]) == ("individual_1", 0)
    np.testing.assert_array_equal(annotation["keypoints"], [[10, 11, 2]])
