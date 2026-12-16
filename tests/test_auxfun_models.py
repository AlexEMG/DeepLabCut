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


import unittest
import urllib.error
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from deeplabcut.utils.auxfun_models import (
    MODELTYPE_FILEPATH_MAP,
    PretrainedWeightsDownloadError,
    check_for_weights,
    download_weights,
)


class CheckForWeightsTestCase(unittest.TestCase):
    def test_filepaths_for_modeltypes(self):
        with TemporaryDirectory() as tmpdir:
            with patch("deeplabcut.utils.auxfun_models.download_weights") as mocked_download:
                for modeltype, expected_path in MODELTYPE_FILEPATH_MAP.items():
                    actual_path = check_for_weights(modeltype, Path(tmpdir))
                self.assertIn(str(expected_path), actual_path)
                if "efficientnet" in modeltype:
                    mocked_download.assert_called_with(modeltype, tmpdir / expected_path.parent)
                else:
                    mocked_download.assert_called_with(modeltype, tmpdir / expected_path)

    def test_bad_modeltype(self):
        actual_path = check_for_weights("dummymodel", "nonexistentpath")
        self.assertEqual(actual_path, "nonexistentpath")


def test_download_weights_failure_explains_manual_placement(tmp_path):
    url = "https://example.invalid/efficientnet-b0.tar.gz"
    (tmp_path / "pretrained_model_urls.yaml").write_text("efficientnet: https://example.invalid/\n")
    forbidden = urllib.error.HTTPError(url, 403, "Forbidden", None, None)

    with patch("urllib.request.urlopen", side_effect=forbidden):
        with pytest.raises(PretrainedWeightsDownloadError) as excinfo:
            download_weights("efficientnet-b0", tmp_path / "efficientnet-b0")

    message = str(excinfo.value)
    assert url in message
    assert "403" in message
    assert str(tmp_path / "efficientnet-b0") in message
    assert excinfo.value.__cause__ is forbidden


def test_download_weights_failure_links_efficientnet_archive(tmp_path):
    (tmp_path / "pretrained_model_urls.yaml").write_text("efficientnet: https://example.invalid/\n")
    forbidden = urllib.error.HTTPError("https://example.invalid/", 403, "Forbidden", None, None)

    with patch("urllib.request.urlopen", side_effect=forbidden):
        with pytest.raises(PretrainedWeightsDownloadError) as excinfo:
            download_weights("efficientnet-b3", tmp_path / "efficientnet-b3")

    assert "https://web.archive.org/web/2025/https://example.invalid/efficientnet-b3.tar.gz" in str(excinfo.value)


@pytest.mark.parametrize("modeltype", ["efficientnet-b0", "efficientnet-b6"])
def test_check_for_weights_warns_efficientnet_end_of_life(tmp_path, modeltype):
    with patch("deeplabcut.utils.auxfun_models.download_weights"):
        with pytest.warns(FutureWarning, match="2026-12-01"):
            check_for_weights(modeltype, tmp_path)


def test_check_for_weights_does_not_warn_for_supported_backbones(tmp_path):
    with patch("deeplabcut.utils.auxfun_models.download_weights"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            check_for_weights("resnet_50", tmp_path)
