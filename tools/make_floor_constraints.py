#!/usr/bin/env python3
"""Write a pip constraints file that pins each dependency to its declared floor.

Used by the ``floor`` canary cell in CI to check that the lower bounds declared
in ``pyproject.toml`` actually install and pass the tests.

For every requirement in ``[project].dependencies`` (and, optionally, the given
extras), the lower bound is pinned to its release series, so pip installs the
newest patch release of the floor (a floor such as ``0.17`` need not exist as a
release itself; scikit-image starts at 0.17.1):

    numpy>=1.22.4                              ->  numpy==1.22.4.*
    pandas[hdf5,performance]>=2.2,<3           ->  pandas==2.2.*
    torch>=2                                   ->  torch==2.0.*
    h5py>=3.15.1; platform_system=='Darwin'    ->  h5py==3.15.1.*; platform_system == "Darwin"

Exact pins (``==``) are kept as they are. Requirements without a lower bound
(e.g. ``timm``) get no constraint of their own. Exclusive lower bounds (``>X``)
have no well-defined floor; they are skipped with a warning.

Dependency groups (dev tooling) are not read, but pip applies the constraints to
the whole install: anything installed alongside, groups included, is resolved
against the pinned floors. Only packages without a declared floor resolve freely.

Usage:
    python tools/make_floor_constraints.py > floors.txt
    python tools/make_floor_constraints.py --extra gui -o floors.txt
    pip install -e . -c floors.txt

Requirements:
    - packaging
    - tomli (Python < 3.11 only)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on the Python 3.10 floor cell
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]


def _warn(message: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        # Surface the warning as an annotation on the workflow run.
        print(f"::warning title=Floor constraints::{message}", file=sys.stderr)
    else:
        print(f"warning: {message}", file=sys.stderr)


def _series_pin(floor: str) -> str:
    """``1.22.4`` -> ``==1.22.4.*``; ``0.17`` -> ``==0.17.*``; ``2`` -> ``==2.0.*``."""
    version = Version(floor)
    if version.epoch or version.pre or version.post or version.dev or version.local:
        return f"=={floor}"
    release = version.release if len(version.release) > 1 else (*version.release, 0)
    return "==" + ".".join(map(str, release)) + ".*"


def floor_constraint(requirement: str) -> str | None:
    """Return a ``name==floor.*[; marker]`` constraint, or None if there is no floor."""
    req = Requirement(requirement)
    if req.url:
        return None

    pin = None
    for spec in req.specifier:
        if spec.operator in ("==", "==="):
            pin = f"{spec.operator}{spec.version}"
        elif spec.operator in (">=", "~=") and "*" not in spec.version:
            pin = _series_pin(spec.version)
        elif spec.operator == ">":
            _warn(
                f"'{requirement}' uses an exclusive lower bound ('>'); "
                "no floor pinned. Prefer '>=' so the floor can be tested."
            )
            return None

    if pin is None:
        return None

    constraint = f"{req.name}{pin}"
    if req.marker is not None:
        constraint += f"; {req.marker}"
    return constraint


def collect_requirements(pyproject: Path, extras: list[str]) -> list[str]:
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    requirements = list(project.get("dependencies", []))
    optional = project.get("optional-dependencies", {})
    for extra in extras:
        if extra not in optional:
            raise SystemExit(f"error: unknown extra '{extra}' in {pyproject}")
        requirements.extend(optional[extra])
    return requirements


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=REPO_ROOT / "pyproject.toml",
        help="Path to pyproject.toml (default: repository root).",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Also pin floors of this optional-dependency extra (repeatable).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write constraints to this file instead of stdout.",
    )
    args = parser.parse_args(argv)

    constraints = []
    for requirement in collect_requirements(args.pyproject, args.extra):
        constraint = floor_constraint(requirement)
        if constraint is not None and constraint not in constraints:
            constraints.append(constraint)

    text = "\n".join(constraints) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
