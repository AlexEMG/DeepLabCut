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

from __future__ import annotations

import itertools
import logging
import platform
import re
import sys
import threading
import traceback
from collections import deque
from collections.abc import Collection, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from importlib import metadata
from pathlib import Path, PurePath, PureWindowsPath
from time import perf_counter_ns

from ._debug_utils import (
    _command_version,
    _env_flag,
    _env_optional_float,
    _which,
)

_DEBUG_HANDLER_ATTR = "_dlc_debug_recorder"
LOG_QUEUE_MAXLEN = 1000

# Parent of every DeepLabCut logger
DLC_LOGGER_NAME = "deeplabcut"

# NOTE @C-Achard 2026-05-13: we may want to centralize env vars in a config/settings module in the future
DLC_LOG_TIMING = _env_flag("DLC_LOG_TIMING", default=False)
DLC_LOG_TIMING_THRESHOLD_MS = _env_optional_float("DLC_LOG_TIMING_THRESHOLD_MS", default=None)


def reload_debug_settings_from_env() -> None:
    """Reload debug/timing settings from environment variables."""
    global DLC_LOG_TIMING, DLC_LOG_TIMING_THRESHOLD_MS

    DLC_LOG_TIMING = _env_flag("DLC_LOG_TIMING", default=False)
    DLC_LOG_TIMING_THRESHOLD_MS = _env_optional_float(
        "DLC_LOG_TIMING_THRESHOLD_MS",
        default=None,
    )


@contextmanager
def log_timing(
    logger: logging.Logger,
    label: str,
    *,
    level: int = logging.DEBUG,
    threshold_ms: float | None = None,
):
    """Lightweight scoped timer for debug instrumentation.

    Uses perf_counter_ns() for monotonic timing.
    Logs only if logger is enabled for the requested level.
    Optionally suppresses tiny timings below ``threshold_ms``.
    """
    if not logger.isEnabledFor(level) or not DLC_LOG_TIMING:
        yield
        return

    effective_threshold_ms = threshold_ms if threshold_ms is not None else DLC_LOG_TIMING_THRESHOLD_MS
    t0 = perf_counter_ns()
    try:
        yield
    finally:
        dt_ms = (perf_counter_ns() - t0) / 1e6
        if effective_threshold_ms is None or dt_ms >= effective_threshold_ms:
            logger.log(level, "%s took %.3f ms", label, dt_ms)


class LogLevelGroup(str, Enum):
    """The level groups logs are kept and shown by: errors (and critical), warnings, and everything below."""

    ERRORS = "Errors"
    WARNINGS = "Warnings"
    LOG = "Logs"

    @classmethod
    def of(cls, levelno: int) -> LogLevelGroup:
        if levelno >= logging.ERROR:
            return cls.ERRORS
        if levelno >= logging.WARNING:
            return cls.WARNINGS
        return cls.LOG


@dataclass(frozen=True)
class RecordedLog:
    created: float
    level: str
    logger_name: str
    message: str
    exc_text: str | None = None
    levelno: int = logging.NOTSET


class InMemoryDebugRecorder(logging.Handler):
    """Lightweight, fail-open in-memory log recorder.

    Safety properties:
    - bounded memory via deque(maxlen=...), one per ``LogLevelGroup``, so a flood of info records (e.g. a long
      training run) does not push out warnings and errors
    - no file/network I/O
    - swallow-all-errors in emit()
    - does not log from inside itself
    - stores only small text snapshots
    """

    def __init__(self, *, capacity: int = LOG_QUEUE_MAXLEN, level: int = logging.DEBUG):
        """
        Args:
            capacity: Most records kept per ``LogLevelGroup``.
            level: Lowest level recorded.
        """
        super().__init__(level=level)
        # (sequence, record): the sequence restores the order across groups
        self._groups: dict[LogLevelGroup, deque[tuple[int, RecordedLog]]] = {
            group: deque(maxlen=max(1, int(capacity))) for group in LogLevelGroup
        }
        self._sequence = itertools.count()
        # Records ever recorded per group, kept or not; readers compare it with what they have seen
        self._totals: dict[LogLevelGroup, int] = dict.fromkeys(LogLevelGroup, 0)
        self._lock = threading.Lock()
        self._dropped = 0

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped

    def emit(self, record: logging.LogRecord) -> None:
        try:
            # Never call logging from here.
            # Never inspect application objects.
            msg = self._safe_message(record)
            exc_text = self._safe_exception_text(record)

            snap = RecordedLog(
                created=float(getattr(record, "created", 0.0) or 0.0),
                level=str(getattr(record, "levelname", "UNKNOWN")),
                logger_name=str(getattr(record, "name", "")),
                message=msg,
                exc_text=exc_text,
                levelno=int(getattr(record, "levelno", logging.NOTSET)),
            )

            group = LogLevelGroup.of(snap.levelno)
            with self._lock:
                self._groups[group].append((next(self._sequence), snap))
                self._totals[group] += 1

        except Exception:
            # Fail open: never let diagnostics interfere with runtime behavior.
            try:
                self._dropped += 1
            except Exception:
                pass

    def clear(self) -> None:
        try:
            with self._lock:
                for records in self._groups.values():
                    records.clear()
                self._dropped = 0
        except Exception:
            pass

    def new_since(self, seen: Mapping[LogLevelGroup, int]) -> dict[LogLevelGroup, tuple[int, list[RecordedLog]]]:
        """Per group, the records ever recorded, and those kept that came after the first ``seen[group]``.

        For readers that follow the recorder, e.g. a log viewer: pass the totals of the previous call. When more
        records came than are kept, only the kept ones are returned; the total still counts them all. Totals
        keep counting through ``clear()``, so a reader's previous totals stay valid.

        Args:
            seen: Per group, the total the reader has seen; missing groups count as zero.
        """
        result = {}
        with self._lock:
            for group, records in self._groups.items():
                total = self._totals[group]
                new = total - seen.get(group, 0)
                kept = list(records)[-new:] if new else []
                result[group] = (total, [record for _, record in kept])
        return result

    def snapshot(self, *, levels: Collection[LogLevelGroup | str] | None = None) -> list[RecordedLog]:
        """The records kept, oldest first.

        Args:
            levels: Level groups to include; ``None`` for all.
        """
        try:
            wanted = list(LogLevelGroup) if levels is None else [LogLevelGroup(group) for group in levels]
            with self._lock:
                entries = [entry for group in wanted for entry in self._groups[group]]
            return [record for _, record in sorted(entries, key=lambda entry: entry[0])]
        except Exception:
            return []

    def render_text(self, *, limit: int = 200, levels: Collection[LogLevelGroup | str] | None = None) -> str:
        """The ``limit`` most recent records as text, oldest first.

        Args:
            limit: Most records rendered.
            levels: Level groups to include; ``None`` for all.
        """
        lines: list[str] = []
        try:
            records = self.snapshot(levels=levels)[-max(1, int(limit)) :]
            if not records:
                if self._dropped:
                    return f"[debug-recorder] no captured logs, {self._dropped} internal failures"
                return ""

            base = records[0].created
            for rec in records:
                ts = datetime.fromtimestamp(rec.created).strftime("%H:%M:%S.%f")[:-3]
                if DLC_LOG_TIMING:
                    rel_ms = (rec.created - base) * 1000.0
                    lines.append(f"{ts} (+{rel_ms:8.1f} ms) | {rec.level:<8} | {rec.logger_name} | {rec.message}")
                else:
                    lines.append(f"{ts} | {rec.level:<8} | {rec.logger_name} | {rec.message}")
                if rec.exc_text:
                    lines.append(rec.exc_text.rstrip())

            if self._dropped:
                lines.append(f"[debug-recorder] dropped internal failures: {self._dropped}")
        except Exception:
            return "[debug-recorder] failed to render logs"
        return "\n".join(lines)

    @staticmethod
    def _safe_message(record: logging.LogRecord) -> str:
        try:
            return record.getMessage()
        except Exception:
            try:
                return str(record.msg)
            except Exception:
                return "<unrenderable log message>"

    @staticmethod
    def _safe_exception_text(record: logging.LogRecord) -> str | None:
        try:
            if not record.exc_info:
                return None
            return "".join(traceback.format_exception(*record.exc_info))
        except Exception:
            return "<exception details unavailable>"


@dataclass(frozen=True)
class DebugSection:
    title: str
    items: dict[str, str]


def install_debug_recorder(
    *,
    logger_name: str = DLC_LOGGER_NAME,
    capacity: int = LOG_QUEUE_MAXLEN,
    handler_level: int = logging.INFO,
    ensure_logger_level: int | None = None,
) -> InMemoryDebugRecorder:
    """Attach a single in-memory recorder to the requested logger namespace.

    Idempotent: repeated calls return the same recorder.

    Args:
        logger_name (str): Logger namespace to attach the recorder to.
        capacity (int): Maximum number of captured records. By default, uses
            LOG_QUEUE_MAXLEN.
        handler_level (int): Minimum level stored by the recorder itself.
        ensure_logger_level (int | None): Controls whether to adjust the target logger
            level.

            - None: never modify the logger level
            - int: lower the logger only if its effective level is more restrictive

    Returns:
        InMemoryDebugRecorder: The attached recorder.
    """
    root_logger = logging.getLogger(logger_name)

    existing = getattr(root_logger, _DEBUG_HANDLER_ATTR, None)
    if isinstance(existing, InMemoryDebugRecorder):
        return existing

    recorder = InMemoryDebugRecorder(capacity=capacity, level=handler_level)
    recorder.set_name("deeplabcut-debug-recorder")

    # Important:
    # - attach only to a DLC-owned logger namespace, not the global root logger
    # - keep propagation unchanged
    # - logger level adjustment, if any, is handled below; "auto" initializes
    #   an unset logger to ``handler_level`` rather than forcing DEBUG
    root_logger.addHandler(recorder)

    if isinstance(ensure_logger_level, int):
        # Only lower verbosity if explicitly requested.
        if root_logger.getEffectiveLevel() > ensure_logger_level:
            root_logger.setLevel(ensure_logger_level)

    setattr(root_logger, _DEBUG_HANDLER_ATTR, recorder)
    return recorder


def get_debug_recorder(*, logger_name: str = DLC_LOGGER_NAME) -> InMemoryDebugRecorder | None:
    logger = logging.getLogger(logger_name)
    recorder = getattr(logger, _DEBUG_HANDLER_ATTR, None)
    return recorder if isinstance(recorder, InMemoryDebugRecorder) else None


# --------------------------
# Environment / version info
# --------------------------


@dataclass(frozen=True)
class LibrarySpec:
    """Small description of a library to report."""

    key: str
    dist_name: str | None = None
    module_name: str | None = None
    prefer_module_version: bool = False

    def resolved_dist_name(self) -> str:
        return self.dist_name or self.key

    def resolved_module_name(self) -> str:
        return self.module_name or self.key


DLC_CORE_LIBS: tuple[LibrarySpec, ...] = (
    LibrarySpec("deeplabcut"),
    LibrarySpec("torch"),
    LibrarySpec("torchvision"),
    LibrarySpec("numpy"),
    LibrarySpec("pandas"),
    LibrarySpec("scipy"),
    LibrarySpec("h5py"),
    LibrarySpec("tables"),
    LibrarySpec("opencv-python", dist_name="opencv-python", module_name="cv2", prefer_module_version=True),
)
DLC_GUI_LIBS: tuple[LibrarySpec, ...] = (
    LibrarySpec("PySide6"),
    LibrarySpec("shiboken6"),
    LibrarySpec("qtpy", dist_name="QtPy"),
    LibrarySpec("qdarkstyle"),
    LibrarySpec("napari"),
    LibrarySpec("napari-deeplabcut", dist_name="napari-deeplabcut", module_name="napari_deeplabcut"),
)
DLC_TF_LIBS: tuple[LibrarySpec, ...] = (
    LibrarySpec("tensorflow"),
    LibrarySpec("tf_keras", dist_name="tf-keras"),
    LibrarySpec("tensorpack"),
    LibrarySpec("tf_slim", dist_name="tf-slim"),
)
DLC_ALL_LIBS_SPECS: tuple[LibrarySpec, ...] = DLC_CORE_LIBS + DLC_GUI_LIBS + DLC_TF_LIBS


def _normalize_library_specs(
    libraries: Iterable[LibrarySpec | str] | None,
) -> tuple[LibrarySpec, ...]:
    if libraries is None:
        return DLC_ALL_LIBS_SPECS

    normalized: list[LibrarySpec] = []
    for item in libraries:
        if isinstance(item, LibrarySpec):
            normalized.append(item)
        else:
            normalized.append(LibrarySpec(str(item)))
    return tuple(normalized)


def _version(dist_name: str) -> str:
    try:
        return metadata.version(dist_name)
    except Exception:
        return "not-installed"


def _module_path(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        p = getattr(mod, "__file__", None)
        return str(Path(p).absolute()) if p else "unknown"
    except Exception:
        return "unknown"


def _safe_tail(pathlike: object) -> str:
    """Redact user-specific absolute paths.

    Keeps only the last 2 path components when possible.
    """
    try:
        p = Path(str(pathlike))
        parts = p.parts
        if len(parts) >= 2:
            return str(Path(*parts[-2:]).as_posix())
        return str(p.as_posix())
    except Exception:
        return str(pathlike)


def _module_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", None)
        if version:
            return str(version)
        return "unknown"
    except Exception:
        return "not-installed"


def collect_version_summary(
    *,
    libraries: Iterable[LibrarySpec | str] | None = None,
    include_module_paths: bool = False,
) -> dict[str, str]:
    specs = _normalize_library_specs(libraries)
    summary: dict[str, str] = {}

    for spec in specs:
        key = spec.key
        module_name = spec.resolved_module_name()

        if spec.prefer_module_version:
            version = _module_version(module_name)
            if version in {"not-installed", "unknown"}:
                version = _version(spec.resolved_dist_name())
        else:
            version = _version(spec.resolved_dist_name())

        summary[key] = version

        if include_module_paths:
            summary[f"{key}_module_path"] = _safe_tail(_module_path(module_name))

    return summary


@dataclass(frozen=True)
class ExecutableSpec:
    """Small description of an external executable to report.

    Args:
        key (str): Label used in the output report.
        command (str | None): Executable name or absolute path to resolve.
        version_args (tuple[str, ...]): Arguments used to query the executable version.
            Defaults to ("-version",).
    """

    key: str
    command: str | None = None
    version_args: tuple[str, ...] = ("-version",)

    def resolved_command(self) -> str:
        return self.command or self.key


DEFAULT_EXECUTABLE_SPECS: tuple[ExecutableSpec, ...] = (ExecutableSpec("ffmpeg"),)


def _normalize_executable_specs(
    executables: Iterable[ExecutableSpec | str] | None,
) -> tuple[ExecutableSpec, ...]:
    if executables is None:
        return DEFAULT_EXECUTABLE_SPECS

    normalized: list[ExecutableSpec] = []
    for item in executables:
        if isinstance(item, ExecutableSpec):
            normalized.append(item)
        else:
            normalized.append(ExecutableSpec(str(item)))
    return tuple(normalized)


def collect_executable_summary(
    *,
    executables: Iterable[ExecutableSpec | str] | None = None,
    include_paths: bool = True,
) -> dict[str, str]:
    specs = _normalize_executable_specs(executables)
    summary: dict[str, str] = {}

    for spec in specs:
        key = spec.key
        command = spec.resolved_command()
        summary[key] = _command_version(command, spec.version_args)
        if include_paths:
            summary[f"{key}_path"] = _safe_tail(_which(command))

    return summary


# --------------------------
# Report formatting
# --------------------------


def format_debug_report(
    *,
    sections: Iterable[DebugSection],
    logs_text: str | None = None,
    log_blocks: Mapping[str, str] | None = None,
) -> str:
    """Render sections, then logs, as Markdown.

    Args:
        sections: Rendered as a heading each, then one ``- key: value`` line per item.
        logs_text: Rendered under ``## Recent logs`` when ``log_blocks`` is ``None``.
        log_blocks: Logs per heading, e.g. ``{"Errors": ..., "Warnings": ...}``, each in its own block, in order.
    """
    lines: list[str] = []

    for section in sections:
        lines.append(f"## {section.title}")
        if section.items:
            for k, v in section.items.items():
                lines.append(f"- {k}: {v}")
        else:
            lines.append("- <no data>")
        lines.append("")

    blocks = {"Recent logs": logs_text} if log_blocks is None else log_blocks
    for title, text in blocks.items():
        lines.append(f"### {title}")
        lines.append("```text")
        lines.append(text or "<no captured logs>")
        lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip("\n")


def build_debug_report(
    *,
    recorder: InMemoryDebugRecorder | None,
    libraries: Iterable[LibrarySpec | str] | None = None,
    executables: Iterable[ExecutableSpec | str] | None = None,
    include_module_paths: bool = False,
    include_executable_paths: bool = True,
    log_limit: int = 300,
    levels: Collection[LogLevelGroup | str] | None = None,
) -> str:
    """Build the debug report: environment, then the recorded logs of each level group, home directory masked.

    Args:
        recorder: Source of the logs; ``None`` renders a placeholder.
        libraries: Libraries to report; ``None`` for DeepLabCut's defaults.
        executables: External tools to report; ``None`` for DeepLabCut's defaults.
        include_module_paths: Whether to report each library's module path.
        include_executable_paths: Whether to report each tool's path.
        log_limit: Most recent records per level group.
        levels: Level groups to include, errors first; ``None`` for all.
    """
    groups = [group for group in LogLevelGroup if levels is None or group in {LogLevelGroup(g) for g in levels}]
    if recorder is None:
        log_blocks = {group.value: "<debug recorder unavailable>" for group in groups}
    else:
        log_blocks = {group.value: recorder.render_text(limit=log_limit, levels=[group]) for group in groups}

    sections = collect_debug_sections(
        libraries=libraries,
        executables=executables,
        include_module_paths=include_module_paths,
        include_executable_paths=include_executable_paths,
    )

    return redact_user_home(format_debug_report(sections=sections, log_blocks=log_blocks))


def redact_user_home(text: str, home: PurePath | None = None) -> str:
    """Replace the home directory by ``~`` in ``text``, e.g. before it is posted publicly.

    Matches the forms a path takes in messages: native separators, forward slashes, and the doubled backslashes of
    ``repr()``; on Windows also any case and the 8.3 short form (e.g. ``C:\\Users\\JANEDO~1``), and wherever the
    home resolves to elsewhere. A match must end the path or be followed by a separator, so ``/home/al`` does not
    match ``/home/alice``. Paths naming the user outside the home directory are left as they are.

    Args:
        text: The text to mask.
        home: The home directory; ``Path.home()`` by default. A pure path applies that platform's rules without
            touching the file system.
    """
    if home is None:
        home = Path.home()
    windows = isinstance(home, PureWindowsPath)
    forms = {str(home), home.as_posix()}
    if isinstance(home, Path):
        forms |= _resolved_home_forms(home)
    if windows:
        forms |= {form.replace("\\", "\\\\") for form in forms if "\\" in form}
    flags = re.IGNORECASE if windows else 0
    # Longest first, so the repr form is replaced before the native form it contains
    for form in sorted((f for f in forms if f not in ("", "/", ".")), key=len, reverse=True):
        text = re.sub(re.escape(form) + r"(?=$|[\\/\s'\"`,;:)\]]|\.(?:\s|$))", "~", text, flags=flags)
    return text


def _resolved_home_forms(home: Path) -> set[str]:
    """The home's other spellings on this machine: its resolved path and, on Windows, its 8.3 short form."""
    forms: set[str] = set()
    try:
        forms.add(str(home.resolve()))
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            buffer = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.kernel32.GetShortPathNameW(str(home), buffer, len(buffer)):
                forms.add(buffer.value)
        except Exception:
            pass
    return {form for form in forms if form != str(home)}


def collect_runtime_summary() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "executable": _safe_tail(sys.executable),
    }


def _section_has_useful_values(items: dict[str, str]) -> bool:
    for value in items.values():
        if value not in {"not-installed", "unknown", "not-found", "unavailable"}:
            return True
    return False


def collect_debug_sections(
    *,
    libraries: Iterable[LibrarySpec | str] | None = None,
    executables: Iterable[ExecutableSpec | str] | None = None,
    include_module_paths: bool = False,
    include_executable_paths: bool = True,
) -> list[DebugSection]:
    sections: list[DebugSection] = []

    # Always include the runtime section first
    sections.append(
        DebugSection(
            title="Runtime",
            items=collect_runtime_summary(),
        )
    )

    # Default grouped report using your built-in constants
    if libraries is None:
        sections.append(
            DebugSection(
                title="DeepLabCut core libraries",
                items=collect_version_summary(
                    libraries=DLC_CORE_LIBS,
                    include_module_paths=include_module_paths,
                ),
            )
        )

        sections.append(
            DebugSection(
                title="GUI libraries",
                items=collect_version_summary(
                    libraries=DLC_GUI_LIBS,
                    include_module_paths=include_module_paths,
                ),
            )
        )

        tf_items = collect_version_summary(
            libraries=DLC_TF_LIBS,
            include_module_paths=include_module_paths,
        )
        if tf_items and _section_has_useful_values(tf_items):
            sections.append(
                DebugSection(
                    title="TensorFlow libraries",
                    items=tf_items,
                )
            )
    else:
        # Custom input
        sections.append(
            DebugSection(
                title="Libraries",
                items=collect_version_summary(
                    libraries=libraries,
                    include_module_paths=include_module_paths,
                ),
            )
        )

    exec_items = collect_executable_summary(
        executables=executables,
        include_paths=include_executable_paths,
    )
    if exec_items:  # report if unavailable
        sections.append(
            DebugSection(
                title="External tools",
                items=exec_items,
            ),
        )

    return sections
