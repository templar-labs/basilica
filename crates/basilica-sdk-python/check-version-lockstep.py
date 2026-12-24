#!/usr/bin/env python3
"""Fail unless the Python SDK's versions are in lockstep.

Checks, relative to this directory:
  * Cargo.toml [package] version == pyproject.toml (tplr-sdk) version
    (maturin builds the wheel from pyproject; a drift makes a tag release
    build an already-published version that PyPI's skip-existing ignores);
  * compat/pyproject.toml (basilica-sdk transition metapackage) has the same
    version, depends on exactly ``tplr-sdk==<version>``, and its
    ``publisher`` extra is exactly ``tplr-sdk[publisher]==<version>``.

Stdlib only (runs on Python 3.10, which lacks tomllib, so it parses the few
keys it needs directly). Usage: check-version-lockstep.py [--expect X.Y.Z]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def _section(text: str, name: str) -> str:
    m = re.search(rf"(?ms)^\[{re.escape(name)}\]\s*$(.*?)(?=^\[|\Z)", text)
    if not m:
        raise SystemExit(f"missing [{name}] section")
    return m.group(1)


def _string(section: str, key: str) -> str:
    m = re.search(rf'(?m)^{re.escape(key)}\s*=\s*"([^"]*)"', section)
    if not m:
        raise SystemExit(f"missing {key}")
    return m.group(1)


def _string_list(section: str, key: str) -> list[str]:
    m = re.search(rf"(?ms)^{re.escape(key)}\s*=\s*\[(.*?)\]\s*$", section)
    if not m:
        raise SystemExit(f"missing {key}")
    return re.findall(r'"([^"]*)"', m.group(1))


def collect(root: pathlib.Path = ROOT) -> dict:
    cargo = (root / "Cargo.toml").read_text()
    sdk = (root / "pyproject.toml").read_text()
    compat = (root / "compat" / "pyproject.toml").read_text()
    compat_project = _section(compat, "project")
    return {
        "cargo_version": _string(_section(cargo, "package"), "version"),
        "sdk_name": _string(_section(sdk, "project"), "name"),
        "sdk_version": _string(_section(sdk, "project"), "version"),
        "compat_name": _string(compat_project, "name"),
        "compat_version": _string(compat_project, "version"),
        "compat_dependencies": _string_list(compat_project, "dependencies"),
        "compat_publisher": _string_list(_section(compat, "project.optional-dependencies"), "publisher"),
    }


def problems(info: dict, expect: str | None = None) -> list[str]:
    v = info["sdk_version"]
    out = []
    if info["sdk_name"] != "tplr-sdk":
        out.append(f"pyproject.toml name is {info['sdk_name']!r}, expected 'tplr-sdk'")
    if info["compat_name"] != "basilica-sdk":
        out.append(f"compat/pyproject.toml name is {info['compat_name']!r}, expected 'basilica-sdk'")
    if expect is not None and v != expect:
        out.append(f"pyproject.toml version {v} != expected {expect}")
    if info["cargo_version"] != v:
        out.append(f"Cargo.toml version {info['cargo_version']} != pyproject.toml version {v}")
    if info["compat_version"] != v:
        out.append(f"compat/pyproject.toml version {info['compat_version']} != pyproject.toml version {v}")
    if info["compat_dependencies"] != [f"tplr-sdk=={v}"]:
        out.append(f"compat/pyproject.toml dependencies {info['compat_dependencies']} != ['tplr-sdk=={v}']")
    if info["compat_publisher"] != [f"tplr-sdk[publisher]=={v}"]:
        out.append(
            f"compat/pyproject.toml publisher extra {info['compat_publisher']} != ['tplr-sdk[publisher]=={v}']"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--expect", help="also require this exact version (e.g. from a release tag)")
    args = parser.parse_args(argv)
    info = collect()
    found = problems(info, args.expect)
    for p in found:
        print(f"version lockstep: {p}", file=sys.stderr)
    if not found:
        print(f"version lockstep OK: tplr-sdk == basilica-sdk == crate == {info['sdk_version']}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
