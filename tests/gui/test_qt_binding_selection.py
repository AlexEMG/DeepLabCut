#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for Qt binding selection in ``deeplabcut.gui``.

qtpy picks a binding once per process, so each scenario runs in a fresh
interpreter. Missing or pre-loaded bindings are simulated through
``sys.modules`` in that interpreter; nothing is uninstalled.

The selector module only depends on the standard library and qtpy, so it is
executed from its file instead of through ``import deeplabcut.gui``, which
would import the whole package in every subprocess.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("qtpy.QtWidgets")

pytestmark = pytest.mark.unittest

GUI_INIT = Path(__file__).resolve().parents[2] / "deeplabcut" / "gui" / "__init__.py"
QT_MODULES = ("PyQt5", "PySide2", "PyQt6", "PySide6")

_LOAD_SELECTOR = (
    "import importlib.util\n"
    f"_spec = importlib.util.spec_from_file_location('_dlc_gui_selector', {str(GUI_INIT)!r})\n"
    "_spec.loader.exec_module(importlib.util.module_from_spec(_spec))\n"
)

_REPORT = (
    "import json, os, warnings\n"
    "warnings.simplefilter('always')\n"
    "with warnings.catch_warnings(record=True) as caught:\n"
    "    exec(compile(_SELECTOR, 'selector', 'exec'))\n"
    "import qtpy\n"
    "print(json.dumps({'api': qtpy.API, 'env': os.environ.get('QT_API'),\n"
    "                  'warnings': [str(w.message) for w in caught]}))\n"
)


def _run(code: str, qt_api: str | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "QT_API"}
    if qt_api is not None:
        env["QT_API"] = qt_api
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _report(prelude: str = "", qt_api: str | None = None) -> dict:
    code = prelude + f"_SELECTOR = {_LOAD_SELECTOR!r}\n" + _REPORT
    proc = _run(code, qt_api=qt_api)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_pyside6_preferred_when_qt_api_unset():
    result = _report()
    assert result["api"] == "pyside6"
    assert result["env"] == "pyside6"


def test_unsupported_qt_api_is_ignored_with_warning():
    result = _report(qt_api="pyqt")
    assert result["api"] == "pyside6"
    assert result["env"] == "pyside6"
    assert any("Ignoring unsupported QT_API='pyqt'" in w for w in result["warnings"])


def test_already_imported_binding_is_selected():
    # A stand-in "PyQt6" without QtCore: selection must request pyqt6, after
    # which qtpy cannot load it and falls back, warning about the request.
    prelude = "import sys, types\nsys.modules['PyQt6'] = types.ModuleType('PyQt6')\n"
    result = _report(prelude)
    assert any("'pyqt6'" in w for w in result["warnings"]), result["warnings"]
    assert result["env"] == result["api"]


def test_missing_qtpy_points_to_gui_extra():
    proc = _run("import sys\nsys.modules['qtpy'] = None\n" + _LOAD_SELECTOR)
    assert proc.returncode != 0
    assert "'qtpy' is not installed" in proc.stderr
    assert "--force-reinstall pyside6" not in proc.stderr


def test_no_binding_points_to_gui_extra():
    blocked = "".join(f"sys.modules[{m!r}] = None\n" for m in QT_MODULES)
    proc = _run("import sys\n" + blocked + _LOAD_SELECTOR)
    assert proc.returncode != 0
    assert "graphics libraries it needs are not installed" in proc.stderr
