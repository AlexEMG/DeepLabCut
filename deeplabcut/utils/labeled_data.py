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
"""Labeled-data files read and written as dlccore's ``LabeledData`` model.

TEMP - This would go away once we merge dlccore's full IO stack

Functions that operate on labels use the model directly. Code that still needs DeepLabCut's wide DataFrame takes it
from ``read_wide_labeled_data``, which keeps the file's header shape.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from dlccore.io.labeled_data import LabeledData, WideHeader


def read_labeled_data(path: str | Path) -> LabeledData:
    """Read a labels H5 file as dlccore's model.

    Frames are path parts (``labeled-data``, video, image), also for files stored with the older flat path index, so
    ``conversioncode.guarantee_multiindex_rows`` is not needed. Single-animal (three-level) files have one individual,
    dlccore's default.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the table is not labeled data the model can read; the message names the problem.
    """
    return LabeledData.from_wide_df(pd.read_hdf(path))


def stored_header(df: pd.DataFrame) -> WideHeader:
    """The header shape a DeepLabCut wide table is stored with: four levels when it names individuals.

    TEMP - dlccore's file API (``LabeledDataFile.wide_header``) tells this once DeepLabCut reads files through it.
    """
    return WideHeader.FOUR_LEVELS if "individuals" in df.columns.names else WideHeader.THREE_LEVELS


def read_wide_labeled_data(path: str | Path) -> pd.DataFrame:
    """Read a labels H5 file through dlccore's model, as DeepLabCut's wide DataFrame with the file's header shape.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the table is not labeled data the model can read; the message names the problem.
    """
    df = pd.read_hdf(path)
    return LabeledData.from_wide_df(df).to_wide_df(header=stored_header(df))
