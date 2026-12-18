#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for selecting MouseLite in the Model Zoo tab."""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from deeplabcut.core.engine import Engine
from deeplabcut.gui.tabs import modelzoo as modelzoo_tab
from deeplabcut.pose_estimation_pytorch.modelzoo.mouselite import (
    MOUSELITE_MODEL_NAME,
    MOUSELITE_SUPERANIMAL,
)


def _make_tab(main_window, qtbot, monkeypatch, available: bool):
    monkeypatch.setattr(modelzoo_tab, "is_mouselite_available", lambda: available)
    main_window.engine = Engine.PYTORCH
    tab = modelzoo_tab.ModelZoo(root=main_window, parent=None, h1_description="Model Zoo")
    qtbot.addWidget(tab)
    tab._on_engine_change(Engine.PYTORCH)
    tab.model_combo.setCurrentText(MOUSELITE_SUPERANIMAL)
    return tab


def _pose_models(tab) -> list[str]:
    return [tab.net_type_selector.itemText(i) for i in range(tab.net_type_selector.count())]


def test_mouselite_is_listed_only_when_installed(main_window, qtbot, monkeypatch):
    assert MOUSELITE_MODEL_NAME in _pose_models(_make_tab(main_window, qtbot, monkeypatch, available=True))
    assert MOUSELITE_MODEL_NAME not in _pose_models(_make_tab(main_window, qtbot, monkeypatch, available=False))


def test_selecting_mouselite_drops_the_detector_and_adaptation(main_window, qtbot, monkeypatch):
    tab = _make_tab(main_window, qtbot, monkeypatch, available=True)
    tab.adapt_checkbox.setChecked(True)

    tab.net_type_selector.setCurrentText(MOUSELITE_MODEL_NAME)

    assert not tab.detector_type_selector.isEnabled()
    assert not tab.adapt_checkbox.isEnabled()
    kwargs = tab._gather_kwargs()
    assert kwargs["model_name"] == MOUSELITE_MODEL_NAME
    assert kwargs["detector_name"] is None
    assert kwargs["video_adapt"] is False

    tab.net_type_selector.setCurrentIndex(0)
    assert tab.detector_type_selector.isEnabled()
    assert tab.adapt_checkbox.isEnabled()
