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
"""Tests for the GUI themes and how the main window applies them."""

import pytest

pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("pytestqt")

from deeplabcut.gui.gui_assets import icon_from_resource
from deeplabcut.gui.themes import DEFAULT_THEME, THEMES, ThemedIcon


@pytest.mark.parametrize("theme", THEMES, ids=lambda theme: theme.name)
def test_every_theme_has_a_stylesheet_and_every_themed_icon(qapp, theme):
    assert set(theme.icons) == set(ThemedIcon)
    for file in theme.icons.values():
        assert not icon_from_resource("icons", file).isNull(), file
    assert theme.stylesheet()


def test_theme_names_are_unique():
    assert len({theme.name for theme in THEMES}) == len(THEMES)


def test_main_window_starts_in_the_default_theme(main_window, qapp):
    assert main_window.theme is DEFAULT_THEME
    assert qapp.styleSheet() == DEFAULT_THEME.stylesheet()
    checked = [action.data() for action in main_window.theme_actions.actions() if action.isChecked()]
    assert checked == [DEFAULT_THEME.name]


def test_the_appearance_menu_lists_every_theme(main_window):
    assert [action.text() for action in main_window.theme_actions.actions()] == [theme.label for theme in THEMES]


@pytest.mark.parametrize("theme", THEMES, ids=lambda theme: theme.name)
def test_choosing_a_theme_applies_it_to_the_existing_actions(main_window, qapp, qtbot, theme):
    help_action = main_window.helpAction
    entry = next(action for action in main_window.theme_actions.actions() if action.data() == theme.name)

    with qtbot.waitSignal(main_window.theme_changed) as emitted:
        entry.trigger()

    assert emitted.args == [theme]
    assert main_window.theme is theme
    assert qapp.styleSheet() == theme.stylesheet()
    assert main_window.helpAction is help_action
    expected = icon_from_resource("icons", theme.icons[ThemedIcon.HELP]).pixmap(16).toImage()
    assert help_action.icon().pixmap(16).toImage() == expected


def test_a_theme_whose_stylesheet_fails_falls_back_to_the_bundled_style(main_window, qapp):
    from dataclasses import replace

    from deeplabcut.gui.gui_assets import get_style_qss

    def fail():
        raise RuntimeError("qdarkstyle unavailable")

    main_window.apply_theme(replace(DEFAULT_THEME, stylesheet=fail))

    assert qapp.styleSheet() == get_style_qss()
