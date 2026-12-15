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
"""GUI themes: the application stylesheet and the icons drawn to stay visible on it.

A theme added to ``THEMES`` is listed in View → Appearance. An icon that depends on the theme gets a ``ThemedIcon``
member and a file in every theme; widgets that draw their own icons follow ``MainWindow.theme_changed``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

import qdarkstyle
from qdarkstyle.dark.palette import DarkPalette
from qdarkstyle.light.palette import LightPalette


class ThemedIcon(str, Enum):
    """The icons that differ between themes."""

    NEW_PROJECT = "new_project"
    OPEN = "open"
    HELP = "help"
    BELL = "bell"


@dataclass(frozen=True)
class Theme:
    """A GUI theme.

    Attributes:
        name: Stable identifier, e.g. to save the user's choice.
        label: Text of the theme's entry in View → Appearance.
        stylesheet: Returns the application's stylesheet.
        icons: File in ``assets/icons`` for each ``ThemedIcon``.
    """

    name: str
    label: str
    stylesheet: Callable[[], str]
    icons: Mapping[ThemedIcon, str]


def _qdarkstyle(palette) -> Callable[[], str]:
    return lambda: qdarkstyle.load_stylesheet(palette=palette)


LIGHT = Theme(
    name="light",
    label="&Light theme",
    stylesheet=_qdarkstyle(LightPalette),
    icons={
        ThemedIcon.NEW_PROJECT: "new_project.png",
        ThemedIcon.OPEN: "open.png",
        ThemedIcon.HELP: "help.png",
        ThemedIcon.BELL: "bell_dark.svg",
    },
)

DARK = Theme(
    name="dark",
    label="&Dark theme",
    stylesheet=_qdarkstyle(DarkPalette),
    icons={
        ThemedIcon.NEW_PROJECT: "new_project2.png",
        ThemedIcon.OPEN: "open2.png",
        ThemedIcon.HELP: "help2.png",
        ThemedIcon.BELL: "bell_white.svg",
    },
)

# In menu order
THEMES: tuple[Theme, ...] = (LIGHT, DARK)
DEFAULT_THEME = DARK
