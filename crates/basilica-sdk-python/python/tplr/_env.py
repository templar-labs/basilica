"""Client-side environment variables: ``TPLR_*``, with ``BASILICA_*`` as fallback.

Every setting the SDK reads from the environment has a ``TPLR_`` name (for
example ``TPLR_API_TOKEN``). The pre-rename ``BASILICA_`` name (for example
``BASILICA_API_TOKEN``) is still read, but only when the ``TPLR_`` variable is
unset or empty, so when both are set the ``TPLR_`` value wins.

Call sites pass the ``TPLR_`` name; the legacy name is derived from it.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional, overload

PREFIX = "TPLR_"
LEGACY_PREFIX = "BASILICA_"


def legacy_name(name: str) -> str:
    """``TPLR_API_TOKEN`` -> ``BASILICA_API_TOKEN``."""
    if not name.startswith(PREFIX):
        raise ValueError(f"expected a {PREFIX}* variable name, got {name!r}")
    return LEGACY_PREFIX + name[len(PREFIX):]


@overload
def getenv(name: str, default: str, environ: Optional[Mapping[str, str]] = None) -> str: ...
@overload
def getenv(name: str, default: None = None, environ: Optional[Mapping[str, str]] = None) -> Optional[str]: ...


def getenv(name: str, default: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Value of ``name`` (a ``TPLR_*`` name), else its ``BASILICA_*`` name, else ``default``.

    A variable set to the empty string counts as unset.
    """
    env = os.environ if environ is None else environ
    for key in (name, legacy_name(name)):
        value = env.get(key)
        if value:
            return value
    return default


def source_name(name: str, environ: Optional[Mapping[str, str]] = None) -> str:
    """The variable :func:`getenv` reads ``name`` from (``TPLR_*`` unless only the legacy one is set)."""
    env = os.environ if environ is None else environ
    if not env.get(name) and env.get(legacy_name(name)):
        return legacy_name(name)
    return name


__all__ = ["PREFIX", "LEGACY_PREFIX", "legacy_name", "getenv", "source_name"]
