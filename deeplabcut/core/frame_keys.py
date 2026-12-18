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
"""Keys under which per-frame data is stored in full-data dicts, shelves and tracklets.

Frames are stored under keys such as `"frame0042"`: the frame index zero-filled to a
width that is chosen by the writer and stored under the `key_str_width` metadata entry.
"""

import re
from collections.abc import Iterable
from typing import Any, Protocol

import numpy as np

_FRAME_KEY_PREFIX = "frame"
_FRAME_KEY_PATTERN = re.compile(_FRAME_KEY_PREFIX + r"([0-9]+)")


class _KeyedData(Protocol):
    def keys(self) -> Iterable[str]: ...

    def __getitem__(self, key: str) -> Any: ...


def frame_key_width(num_frames: int | None, default: int = 5) -> int:
    """Returns the zero-fill width for frame keys in a full-data dict.

    Args:
        num_frames: The number of frames in the video, if known.
        default: The width to use when the number of frames is unknown.

    Returns:
        The number of leading zeros to pad frame indices with.
    """
    if num_frames is None:
        return default
    if num_frames <= 1:
        return 1
    return int(np.ceil(np.log10(num_frames)))


def frame_key(index: int, width: int) -> str:
    """Returns the key under which the data for a frame is stored.

    Args:
        index: The index of the frame.
        width: The zero-fill width of the keys, as stored under the `key_str_width`
            metadata entry (see `frame_key_width`).

    Returns:
        The frame key, e.g. `frame_key(7, 3) == "frame007"`.
    """
    return _FRAME_KEY_PREFIX + str(index).zfill(width)


def frame_index(key: str | int, strict: bool = True) -> int | None:
    """Returns the index of the frame stored under a key; the inverse of `frame_key`.

    The index is parsed from the key itself, so it does not depend on the zero-fill
    width the key was written with. Integer keys are frame indices already: some
    tracks in tracklet pickles (e.g. the "single" track of unique bodyparts) use them.

    Args:
        key: A frame key, e.g. `"frame007"`, or a frame index.
        strict: Whether to raise for a key that is not a frame key. If False, None is
            returned for such keys instead.

    Returns:
        The frame index, e.g. `frame_index("frame007") == 7`, or None if `key` is not
        a frame key and `strict` is False.

    Raises:
        ValueError: If `key` is not a frame key (e.g. `"metadata"`) and `strict` is
            True.
    """
    if isinstance(key, (int, np.integer)):
        return int(key)
    match = _FRAME_KEY_PATTERN.fullmatch(key) if isinstance(key, str) else None
    if match is None:
        if strict:
            raise ValueError(f"{key!r} is not a frame key (expected e.g. 'frame007').")
        return None
    return int(match.group(1))


def read_frame_key_width(data: _KeyedData) -> int:
    """Returns the zero-fill width of the frame keys of a full-data dict or shelf.

    Readers must use this instead of recomputing the width from a frame count, as the
    count used by the writer (from the video metadata) can differ from the number of
    frames that were stored.

    Args:
        data: A full-data dict, or an open shelf. It may have a `metadata` entry.

    Returns:
        The `key_str_width` stored in the metadata. For data written without it (e.g.
        feature shelves written by the TensorFlow engine, which have no `metadata`
        entry), the width is inferred from the stored frame keys. As `zfill` never
        truncates, the shortest frame key gives the width.
    """
    try:
        metadata = data["metadata"]
    except KeyError:
        metadata = {}
    width = metadata.get("key_str_width")
    if width is not None:
        return width

    key_lengths = [len(key) for key in data.keys() if isinstance(key, str) and _FRAME_KEY_PATTERN.fullmatch(key)]
    if key_lengths:
        return min(key_lengths) - len(_FRAME_KEY_PREFIX)
    return frame_key_width(0)
