#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for the GUI log panel and its bell."""

import logging
import threading

import pytest

pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("pytestqt")

from qtpy import QtGui, QtWidgets

from deeplabcut.core.debug import InMemoryDebugRecorder, LogLevelGroup
from deeplabcut.gui import log_panel as log_panel_mod
from deeplabcut.gui.dialogs.debug_dialog import DebugTextDialog
from deeplabcut.gui.log_panel import (
    ERROR_COLOR,
    WARNING_COLOR,
    LogBellIcon,
    LogPanel,
)

logger = logging.getLogger("deeplabcut.tests.log_panel")


@pytest.fixture
def recorder(caplog):
    """A fresh recorder on the ``deeplabcut`` logger, at INFO like the GUI's, removed afterwards."""
    caplog.set_level(logging.INFO, logger="deeplabcut")
    recorder = InMemoryDebugRecorder(capacity=1000, level=logging.INFO)
    root = logging.getLogger("deeplabcut")
    root.addHandler(recorder)
    yield recorder
    root.removeHandler(recorder)


@pytest.fixture
def panel(qtbot, recorder):
    widget = LogPanel(recorder)
    qtbot.addWidget(widget)
    yield widget
    widget.detach()


def test_records_from_before_the_panel_show_on_its_first_refresh(qtbot, recorder):
    logger.warning("logged at startup")
    widget = LogPanel(recorder)
    qtbot.addWidget(widget)
    try:
        widget.refresh()

        assert "logged at startup" in widget.warnings.text.toPlainText()
    finally:
        widget.detach()


def test_records_go_to_the_section_of_their_level(panel):
    logger.info("an info")
    logger.warning("a warning")
    logger.error("an error")
    logger.critical("a critical")
    panel.refresh()

    assert "tests.log_panel  an info" in panel.log.text.toPlainText()
    assert "a warning" in panel.warnings.text.toPlainText()
    assert "an error" in panel.errors.text.toPlainText()
    assert "a critical" in panel.errors.text.toPlainText()


def test_debug_records_and_other_loggers_are_left_out(panel):
    logger.debug("a debug message")
    logging.getLogger("not_deeplabcut").warning("a third-party warning")
    panel.refresh()

    assert all(section.count == 0 for section in panel.sections)


def test_records_reach_the_panel_through_its_timer(panel, qtbot):
    logger.warning("a warning")

    qtbot.waitUntil(lambda: panel.warnings.count == 1)


def test_only_warnings_and_errors_expand_on_their_first_line(panel):
    assert not any(section.expanded for section in panel.sections)

    logger.info("an info")
    logger.warning("a warning")
    panel.refresh()

    assert not panel.log.expanded
    assert panel.warnings.expanded
    assert not panel.errors.expanded
    assert panel.warnings.header.text() == "Warnings"
    assert panel.warnings.pill.text() == "1"
    assert panel.warnings.pill.isVisibleTo(panel.warnings)
    assert not panel.errors.pill.isVisibleTo(panel.errors)
    assert panel.log.header.text() == "Logs"
    assert panel.log.pill.text() == "1"


def test_only_warnings_and_errors_have_an_accent(panel):
    assert panel.errors.accent == log_panel_mod.ERROR_COLOR
    assert panel.warnings.accent == log_panel_mod.WARNING_COLOR
    assert panel.log.accent is None


def test_strips_run_edge_to_edge_with_a_gap_at_each_joint(panel):
    panel.resize(400, 600)
    panel.warnings.set_expanded(True)
    panel.show()
    panel.layout().activate()

    strips = panel.strip_paths()

    assert [color for color, _ in strips] == [
        log_panel_mod.LOG_STRIP_COLOR,
        log_panel_mod.WARNING_COLOR,
        log_panel_mod.ERROR_COLOR,
    ]
    rects = [path.boundingRect() for _, path in strips]
    radius = log_panel_mod.STRIP_WIDTH / 2
    assert rects[0].top() == 0
    assert rects[-1].bottom() == panel.height()
    for upper, lower in zip(rects, rects[1:], strict=False):
        # The lower strip's cap reaches into the upper strip's notch, short of it by the gap
        assert lower.top() == upper.bottom() - radius + log_panel_mod.STRIP_GAP


def test_a_section_collapsed_by_the_user_stays_collapsed(panel):
    logger.warning("first")
    panel.refresh()
    panel.warnings.set_expanded(False)

    logger.warning("second")
    panel.refresh()

    assert not panel.warnings.expanded


def test_each_section_keeps_its_own_line_cap(qtbot, recorder, monkeypatch):
    monkeypatch.setattr(log_panel_mod, "WARNING_LINE_CAP", 3)
    widget = LogPanel(recorder)
    qtbot.addWidget(widget)
    try:
        for i in range(5):
            logger.warning(f"warning {i}")
            widget.refresh()

        assert widget.warnings.text.toPlainText().splitlines()[0].endswith("warning 2")
        assert widget.warnings.text.document().blockCount() == 3
        assert widget.warnings.count == 5
        assert widget.log.text.maximumBlockCount() == log_panel_mod.LOG_LINE_CAP
    finally:
        widget.detach()


def test_a_backlog_from_a_worker_thread_is_bounded_and_shown_in_one_refresh(panel, recorder, monkeypatch):
    """While the GUI thread is busy (e.g. training), the recorder keeps records up to its cap; no events queue."""
    cap = panel.log.text.maximumBlockCount()
    n = 3 * cap

    def train():
        for i in range(n):
            logger.info(f"epoch {i}")
        logger.warning("loss is NaN")

    worker = threading.Thread(target=train)
    worker.start()
    worker.join()

    assert panel.log.count == 0  # nothing reached a widget from the worker thread
    assert len(recorder.snapshot(levels=[LogLevelGroup.LOG])) == cap

    appended = []
    monkeypatch.setattr(panel.log.text, "appendPlainText", appended.append)
    panel.refresh()

    assert panel.log.count == n
    assert appended == []  # replaced in one update, not appended line by line
    lines = panel.log.text.toPlainText().splitlines()
    assert len(lines) == cap
    assert lines[-1].endswith(f"epoch {n - 1}")
    assert panel.warnings.count == 1


def test_the_bell_counts_the_session_beyond_the_line_cap(qtbot):
    bell = LogBellIcon()
    assert bell.dot_color is None

    bell.set_counts(warnings=600, errors=0)
    assert (bell.total, bell.dot_color) == (600, WARNING_COLOR)

    bell.set_counts(warnings=600, errors=1)
    assert (bell.total, bell.dot_color) == (601, ERROR_COLOR)


def test_the_bell_follows_the_panel(panel, qtbot):
    bell = LogBellIcon()
    panel.counts_changed.connect(bell.set_counts)

    logger.info("not counted")
    logger.warning("a warning")
    logger.error("an error")
    panel.refresh()

    assert (bell.warnings, bell.errors, bell.dot_color) == (1, 1, ERROR_COLOR)


def test_copy_takes_the_selection_else_the_whole_section(panel):
    logger.warning("first")
    logger.warning("second")
    panel.refresh()
    clipboard = QtWidgets.QApplication.clipboard()

    panel.warnings.copy()
    assert clipboard.text().splitlines()[1].endswith("second")

    cursor = panel.warnings.text.textCursor()
    cursor.movePosition(QtGui.QTextCursor.Start)
    cursor.movePosition(QtGui.QTextCursor.Down, QtGui.QTextCursor.KeepAnchor)
    cursor.movePosition(QtGui.QTextCursor.EndOfBlock, QtGui.QTextCursor.KeepAnchor)
    panel.warnings.text.setTextCursor(cursor)
    panel.warnings.copy()
    assert clipboard.text().splitlines()[0].endswith("first")
    assert clipboard.text().splitlines()[1].endswith("second")


def test_open_in_debug_report_asks_for_the_sections_level(panel, qtbot):
    with qtbot.waitSignal(panel.report_requested) as blocker:
        panel.warnings.report_requested.emit(panel.warnings.title)

    assert blocker.args == [LogLevelGroup.WARNINGS.value]
    assert [s.title for s in panel.sections] == [
        g.value for g in (LogLevelGroup.LOG, LogLevelGroup.WARNINGS, LogLevelGroup.ERRORS)
    ]


def test_debug_dialog_passes_the_checked_levels_to_its_provider(qtbot):
    calls = []

    def provider(levels):
        calls.append(list(levels))
        return "report"

    dialog = DebugTextDialog(title="t", text_provider=provider, filters=["Errors", "Warnings", "Logs"])
    qtbot.addWidget(dialog)
    dialog.refresh_text()
    assert calls[-1] == ["Errors", "Warnings", "Logs"]  # all checked by default

    dialog._filters["Logs"].setChecked(False)
    assert calls[-1] == ["Errors", "Warnings"]

    dialog.set_checked_filters(["Errors"])
    assert dialog.checked_filters() == ["Errors"]


def test_panel_request_opens_the_debug_report_on_that_level(main_window, monkeypatch):
    monkeypatch.setattr("deeplabcut.core.debug.debug_logger.collect_debug_sections", lambda **kwargs: [])

    main_window.log_panel.report_requested.emit(LogLevelGroup.ERRORS.value)

    dialog = main_window._dlc_debug_dialog
    assert dialog.checked_filters() == [LogLevelGroup.ERRORS.value]
    dialog.close()


def test_issue_report_button_opens_the_debug_report_with_every_level(main_window, monkeypatch):
    monkeypatch.setattr("deeplabcut.core.debug.debug_logger.collect_debug_sections", lambda **kwargs: [])
    main_window.log_panel.report_requested.emit(LogLevelGroup.ERRORS.value)  # leaves only Errors checked

    main_window.log_panel.issue_report_button.click()

    dialog = main_window._dlc_debug_dialog
    assert dialog.isVisible()
    assert dialog.checked_filters() == [group.value for group in LogLevelGroup]
    dialog.close()


def test_the_bell_draws_its_dot_into_the_icon(qtbot):
    bell = LogBellIcon()
    without_dot = bell.icon().pixmap(64).toImage()

    bell.set_counts(warnings=1, errors=0)

    assert bell.icon().pixmap(64).toImage() != without_dot


def test_main_window_has_the_bell_before_help_and_a_hidden_log_dock(main_window):
    actions = main_window.toolbar.actions()
    assert actions.index(main_window.helpAction) == actions.index(main_window.log_bell) + 1
    dock = main_window.log_panel.parentWidget()
    assert isinstance(dock, QtWidgets.QDockWidget)
    assert dock.isHidden()

    main_window.log_bell.trigger()
    assert not dock.isHidden()

    main_window.log_bell.trigger()
    assert dock.isHidden()


@pytest.mark.parametrize("theme", ["lightmode", "darkmode"])
def test_the_bell_stays_in_the_toolbar_across_theme_changes(main_window, theme):
    main_window.log_bell.set_counts(warnings=2, errors=0)

    getattr(main_window, theme)()

    assert main_window.log_bell in main_window.toolbar.actions()
    assert main_window.log_bell.total == 2
