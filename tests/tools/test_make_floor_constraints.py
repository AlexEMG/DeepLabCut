from pathlib import Path

import pytest

from tools.make_floor_constraints import floor_constraint, main


# These are meant to test the parser, and do not strictly need to track current deps
@pytest.mark.parametrize(
    "requirement, expected",
    [
        ("numpy>=1.22.4", "numpy==1.22.4.*"),
        ("pandas[hdf5,performance]>=2.2,<3", "pandas==2.2.*"),
        ("matplotlib>=3.5,!=3.7,!=3.7.1", "matplotlib==3.5.*"),
        ("torch>=2", "torch==2.0.*"),
        ("tensorpack~=0.11", "tensorpack==0.11.*"),
        ("tensorflow==2.14", "tensorflow==2.14"),
        ("foo>=1.0rc1", "foo==1.0rc1"),
        (
            "h5py>=3.15.1; platform_system=='Darwin'",
            'h5py==3.15.1.*; platform_system == "Darwin"',
        ),
        # No lower bound: left unconstrained.
        ("timm", None),
        ("albumentations<=1.4.3", None),
    ],
)
def test_floor_constraint(requirement, expected):
    assert floor_constraint(requirement) == expected


def test_exclusive_lower_bound_is_skipped_with_warning(capsys):
    assert floor_constraint("tables>3.8") is None
    assert "tables>3.8" in capsys.readouterr().err


def test_main_writes_constraints_for_dependencies_and_extras(tmp_path: Path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[project]
name = "demo"
dependencies = ["numpy>=1.22.4", "timm", "scipy>=1.9"]

[project.optional-dependencies]
gui = ["qtpy>=2.4"]
""",
        encoding="utf-8",
    )
    out = tmp_path / "floors.txt"

    assert main(["--pyproject", str(pyproject), "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").splitlines() == [
        "numpy==1.22.4.*",
        "scipy==1.9.*",
    ]

    main(["--pyproject", str(pyproject), "--extra", "gui", "-o", str(out)])
    assert "qtpy==2.4.*" in out.read_text(encoding="utf-8").splitlines()

    with pytest.raises(SystemExit):
        main(["--pyproject", str(pyproject), "--extra", "nope"])
