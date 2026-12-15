#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for opening a GitHub issue from the debug report, and its agreement with the bug report form."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("pytestqt")

from qtpy import QtGui

from deeplabcut.core.engine import Engine
from deeplabcut.gui.dialogs import debug_dialog
from deeplabcut.gui.dialogs.debug_dialog import (
    BUG_REPORT_ENGINE_FIELD,
    BUG_REPORT_ENGINES,
    BUG_REPORT_LOGS_LABEL,
    BUG_REPORT_MODE_FIELD,
    BUG_REPORT_MODES,
    BUG_REPORT_TEMPLATE,
    DebugTextDialog,
    bug_report_url,
)

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "ISSUE_TEMPLATE" / BUG_REPORT_TEMPLATE


@pytest.fixture(scope="module")
def form_fields() -> list[dict]:
    if not TEMPLATE.parent.is_dir():
        pytest.skip("Not a source checkout: .github/ISSUE_TEMPLATE is absent")
    assert TEMPLATE.is_file(), f"The GUI links to {BUG_REPORT_TEMPLATE}, which no longer exists"
    return yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))["body"]


def _field(fields: list[dict], field_id: str) -> dict:
    matches = [field for field in fields if field.get("id") == field_id]
    assert matches, f"{BUG_REPORT_TEMPLATE} has no field with id {field_id!r}, which the GUI prefills"
    return matches[0]


@pytest.mark.parametrize(
    "field_id, values",
    [
        (BUG_REPORT_ENGINE_FIELD, BUG_REPORT_ENGINES),
        (BUG_REPORT_MODE_FIELD, tuple(BUG_REPORT_MODES.values())),
    ],
)
def test_prefilled_dropdowns_still_offer_the_values_the_gui_sends(form_fields, field_id, values):
    """Drift check: GitHub ignores a prefill that no longer matches, so a changed form would fail silently."""
    field = _field(form_fields, field_id)

    assert field["type"] == "dropdown"
    assert set(values) <= set(field["attributes"]["options"])


def test_the_logs_field_the_status_message_names_still_exists(form_fields):
    labels = [field.get("attributes", {}).get("label") for field in form_fields]

    assert BUG_REPORT_LOGS_LABEL in labels


def test_every_engine_maps_to_an_option_of_the_form():
    assert {engine.aliases[0] for engine in Engine} <= set(BUG_REPORT_ENGINES)


def test_bug_report_url_prefills_what_is_known():
    url = urlsplit(bug_report_url(engine="pytorch", multi_animal=True))
    query = parse_qs(url.query)

    assert url.path.endswith("/issues/new")
    assert query == {
        "template": [BUG_REPORT_TEMPLATE],
        BUG_REPORT_ENGINE_FIELD: ["pytorch"],
        BUG_REPORT_MODE_FIELD: ["multi animal"],
    }


def test_bug_report_url_leaves_unknown_values_blank():
    query = parse_qs(urlsplit(bug_report_url(engine="jax", multi_animal=None)).query)

    assert query == {"template": [BUG_REPORT_TEMPLATE]}


def test_open_a_github_issue_copies_the_report_then_opens_the_url(qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(debug_dialog.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()) or True)
    dialog = DebugTextDialog(title="t", text_provider=lambda: "the report", issue_url_provider=lambda: "https://x/new")
    qtbot.addWidget(dialog)
    dialog.refresh_text()

    dialog._issue_btn.click()

    assert QtGui.QGuiApplication.clipboard().text() == "the report"
    assert opened == ["https://x/new"]
    assert BUG_REPORT_LOGS_LABEL in dialog._status_label.text()


def test_the_issue_button_is_hidden_without_a_url(qtbot):
    dialog = DebugTextDialog(title="t", text_provider=lambda: "")
    qtbot.addWidget(dialog)

    assert dialog._issue_btn.isHidden()


def test_update_content_hides_the_issue_button_only_when_told_to(qtbot):
    dialog = DebugTextDialog(title="t", text_provider=lambda: "", issue_url_provider=lambda: "https://x/new")
    qtbot.addWidget(dialog)

    dialog.update_content(title="kept")
    assert not dialog._issue_btn.isHidden()

    dialog.update_content(issue_url_provider=None)
    assert dialog._issue_btn.isHidden()


def test_the_issue_report_provider_still_works_without_levels():
    """``make_issue_report_provider`` is public; its provider took no argument before level filters."""
    provider = debug_dialog.make_issue_report_provider(recorder=None)

    assert provider() == provider(levels=None)


def test_main_window_reports_its_engine_and_no_mode_without_a_project(main_window):
    query = parse_qs(urlsplit(main_window._bug_report_url()).query)

    assert query[BUG_REPORT_ENGINE_FIELD] == [main_window.engine.aliases[0]]
    assert BUG_REPORT_MODE_FIELD not in query
