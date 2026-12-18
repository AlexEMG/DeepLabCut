#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for the confirmation shown before creating a dataset with an end-of-life backbone."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("pytestqt")

from qtpy import QtWidgets

from deeplabcut.gui.tabs.create_training_dataset import CreateTrainingDataset


def _confirm(net_type: str):
    tab = SimpleNamespace(root=SimpleNamespace(writer=MagicMock()))
    return CreateTrainingDataset._confirm_end_of_life_net(tab, net_type), tab.root.writer


@pytest.mark.parametrize(("answer", "expected"), [(QtWidgets.QMessageBox.Yes, True), (QtWidgets.QMessageBox.No, False)])
def test_end_of_life_net_asks_for_confirmation(qapp, monkeypatch, answer, expected):
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: answer)

    confirmed, writer = _confirm("efficientnet-b0")

    assert confirmed is expected
    assert writer.write.called is not expected


def test_supported_net_does_not_ask(qapp, monkeypatch):
    def fail(self):
        raise AssertionError("no dialog expected")

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fail)

    confirmed, _ = _confirm("resnet_50")

    assert confirmed is True
