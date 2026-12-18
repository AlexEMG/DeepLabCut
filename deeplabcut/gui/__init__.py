#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#

import os
import sys
import warnings
from importlib.util import find_spec
from pathlib import Path

# Selection precedence:
#   1. Explicit, valid, user-set QT_API always wins (invalid values are
#      ignored with a warning);
#   2. Otherwise an already imported binding wins
#   3. Otherwise PySide6. qtpy's own default order (pyqt5, pyside2, pyqt6,
#      pyside6) puts PySide6 LAST, so an environment that also has PyQt6
#      (napari[all], for instance) would silently demote without this;
#   4. Otherwise leave QT_API unset and let qtpy autodetect.
_MODULE_TO_QT_API = (
    ("PyQt5", "pyqt5"),
    ("PySide2", "pyside2"),
    ("PyQt6", "pyqt6"),
    ("PySide6", "pyside6"),
)
_VALID_QT_APIS = tuple(api for _, api in _MODULE_TO_QT_API)

_INSTALL_DOCS_URL = "https://deeplabcut.github.io/DeepLabCut/docs/installation.html"


def _no_binding_message(qtpy_missing: bool = False) -> str:
    if qtpy_missing:
        cause = (
            "The DeepLabCut GUI could not start: the Qt compatibility layer 'qtpy' is not installed.\n\n"
            "Install the GUI dependencies with\n"
            "    pip install 'deeplabcut[gui]'"
        )
    elif find_spec("PySide6") is None:
        cause = (
            "The DeepLabCut GUI could not start: the graphics libraries it needs are not installed.\n\n"
            "Install the GUI dependencies with\n"
            "    pip install 'deeplabcut[gui]'"
        )
    else:
        cause = (
            "The DeepLabCut GUI could not start: PySide6 is installed but could not be loaded.\n\n"
            "The installation is likely incomplete. Try\n"
            "    pip install --force-reinstall pyside6"
        )

    return (
        f"{cause}\n\n"
        f"Python currently in use:\n    {sys.executable}\n\n"
        "If that is not the environment you expected, activate the correct conda environment "
        "(for example `conda activate DEEPLABCUT`) and try again.\n\n"
        f"Installation help: {_INSTALL_DOCS_URL}"
    )


_user_qt_api = (os.environ.get("QT_API") or "").lower()
if _user_qt_api and _user_qt_api not in _VALID_QT_APIS:
    # Previously QT_API was overwritten unconditionally, so stale values (e.g.
    # IPython's legacy "pyqt") worked. Keep that working: warn and ignore it,
    # rather than letting qtpy raise on import.
    warnings.warn(
        f"Ignoring unsupported QT_API={_user_qt_api!r} (valid values: {', '.join(_VALID_QT_APIS)}); "
        "DeepLabCut will select a Qt binding automatically.",
        UserWarning,
        stacklevel=2,
    )
    del os.environ["QT_API"]
    _user_qt_api = ""

if not _user_qt_api:
    _already_loaded = next((api for module, api in _MODULE_TO_QT_API if module in sys.modules), None)
    if _already_loaded is not None:
        os.environ["QT_API"] = _already_loaded
    elif find_spec("PySide6") is not None:
        # find_spec does not import PySide6.
        # Let qtpy import so version checks and
        # its QT_API write-back still run
        os.environ["QT_API"] = "pyside6"

try:
    import qtpy  # noqa: F401  imported side effect: binding selection
except ImportError as err:
    raise ImportError(_no_binding_message(qtpy_missing=err.name == "qtpy")) from err

# qtpy rewrites QT_API to the binding it actually loaded, but be explicit:
# matplotlib's backends/qt_compat.py also reads QT_API and must not end up on a
# different binding. It expects the lowercase form, which is `qtpy.API`.
os.environ["QT_API"] = qtpy.API

BASE_DIR = Path(__file__).parent
