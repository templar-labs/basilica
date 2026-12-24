"""The basilica-sdk transition metapackage stays pinned to tplr-sdk.

compat/pyproject.toml builds the ``basilica-sdk`` distribution: no modules, a
dependency on exactly ``tplr-sdk==<version>``. These tests run the same
lockstep check CI and bump-version.sh use, and pin the metapackage's shape.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_version_lockstep", ROOT / "check-version-lockstep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_versions_and_pins_are_in_lockstep():
    checker = _load_checker()
    info = checker.collect(ROOT)
    assert checker.problems(info) == []
    v = info["sdk_version"]
    assert info["cargo_version"] == v
    assert info["compat_version"] == v
    assert info["compat_dependencies"] == [f"tplr-sdk=={v}"]
    assert info["compat_publisher"] == [f"tplr-sdk[publisher]=={v}"]


def test_lockstep_script_cli_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "check-version-lockstep.py")], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr


def test_checker_detects_drift():
    checker = _load_checker()
    info = checker.collect(ROOT)
    v = info["sdk_version"]
    assert checker.problems({**info, "compat_dependencies": ["tplr-sdk==0.0.1"]})
    assert checker.problems({**info, "compat_dependencies": [f"tplr-sdk>={v}"]})
    assert checker.problems({**info, "compat_version": "0.0.1"})
    assert checker.problems({**info, "compat_publisher": []})
    assert checker.problems({**info, "cargo_version": "0.0.1"})
    assert checker.problems(info, expect="999.0.0")


def test_installed_version_matches_pyproject():
    from importlib.metadata import PackageNotFoundError, version

    import pytest

    import tplr

    try:
        installed = version("tplr-sdk")
    except PackageNotFoundError:
        pytest.skip("tplr-sdk is not installed (source tree on PYTHONPATH)")
    info = _load_checker().collect(ROOT)
    # Editable/dev installs report the pyproject version via tplr-sdk metadata.
    assert installed == info["sdk_version"]
    assert tplr.__version__ == installed


def test_metapackage_ships_no_modules():
    text = (ROOT / "compat" / "pyproject.toml").read_text()
    assert re.search(r"(?m)^bypass-selection\s*=\s*true\s*$", text), "wheel must be metadata-only"
    assert "packages" not in re.sub(r"(?m)#.*$", "", text).split("[tool.hatch.build.targets.wheel]")[1]
    compat_dir = ROOT / "compat"
    assert not list(compat_dir.rglob("*.py")), "compat/ must not contain Python modules"


def test_metapackage_extras_cover_the_sdk_extras_users_install():
    sdk = (ROOT / "pyproject.toml").read_text()
    compat = (ROOT / "compat" / "pyproject.toml").read_text()
    # Every user-facing extra of tplr-sdk (all but dev) is forwarded.
    sdk_extras = set(re.findall(r"(?m)^([a-z][a-z0-9_-]*)\s*=\s*\[", sdk.split("[project.optional-dependencies]")[1].split("\n[")[0]))
    compat_extras = set(
        re.findall(r"(?m)^([a-z][a-z0-9_-]*)\s*=\s*\[", compat.split("[project.optional-dependencies]")[1].split("\n[")[0])
    )
    assert sdk_extras - {"dev"} <= compat_extras
