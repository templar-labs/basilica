"""Backwards compatibility for the pre-rename ``basilica`` import name.

The SDK's import package is ``tplr`` (distribution ``tplr-sdk``). The
``basilica`` package that ships in the same wheel is a thin alias: importing
it calls :func:`install_basilica_alias`, which

* makes ``sys.modules["basilica"]`` the ``tplr`` package itself, so
  ``basilica.X is tplr.X`` for every attribute (classes, exceptions,
  decorators, constants) and monkeypatching either name patches both;
* registers a meta-path finder that resolves ``basilica.<sub>`` to the very
  same module object as ``tplr.<sub>`` (``from basilica.publisher import
  PolicyStorage`` keeps working, without loading a second copy of the module
  and without breaking ``isinstance`` checks). Submodules stay lazy: nothing
  is imported until it is asked for, exactly like ``tplr``.

``python -m basilica.rl_watch`` keeps working too (the alias loader serves the
real module's code to ``runpy``).

The pre-rename class names (``BasilicaClient``, ``BasilicaError``) resolve to
the same objects as ``TemplarClient`` / ``TemplarError`` from both ``tplr`` and
``basilica`` and emit :class:`BasilicaNameDeprecationWarning` (see
:data:`RENAMED_NAMES`).

Importing ``basilica`` emits :class:`BasilicaImportDeprecationWarning`, a
``DeprecationWarning`` subclass. Python shows it only when the import happens
in ``__main__`` (scripts, notebooks); silence it by switching to ``import
tplr`` or with::

    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*'basilica' import name")
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from types import ModuleType
from typing import Optional, Sequence

OLD_NAME = "basilica"
NEW_NAME = "tplr"


class BasilicaImportDeprecationWarning(DeprecationWarning):
    """Emitted when code imports the SDK under its old ``basilica`` name."""


class BasilicaNameDeprecationWarning(DeprecationWarning):
    """Emitted when code uses a pre-rename class name such as ``BasilicaClient``."""


#: Pre-rename public names and the names they now have. The old name resolves
#: (through a module ``__getattr__``) to the very same object as the new one,
#: so ``isinstance`` checks, ``except`` clauses and subclasses keep working.
RENAMED_NAMES = {
    "BasilicaClient": "TemplarClient",
    "BasilicaError": "TemplarError",
}

_MISSING = object()


def renamed_attribute(module_globals: dict, name: str):
    """Resolve a pre-rename name from ``module_globals``, warning once per call site.

    Returns the object bound to the new name, or ``_MISSING`` when ``name`` is
    not a renamed name defined in that module (the caller then raises its usual
    ``AttributeError``).
    """
    new_name = RENAMED_NAMES.get(name)
    if new_name is None or new_name not in module_globals:
        return _MISSING
    # ``from tplr import BasilicaClient`` looks the name up twice: once from
    # importlib's ``_handle_fromlist`` (a ``hasattr`` probe) and once from the
    # importing code. Warn only for the latter, so the warning is emitted once
    # and attributed to the user's line.
    caller = sys._getframe(2)
    if caller.f_code.co_filename.startswith("<frozen importlib"):
        return module_globals[new_name]
    warnings.warn(
        f"'{name}' is deprecated; it is now '{new_name}' (the same class). "
        f"Replace {name} with {new_name}.",
        BasilicaNameDeprecationWarning,
        stacklevel=3,
    )
    return module_globals[new_name]


DEPRECATION_MESSAGE = (
    "The 'basilica' import name is deprecated; the Templar SDK is now imported as "
    "'tplr' (pip install tplr-sdk). Replace 'import basilica' with 'import tplr' "
    "(or 'from basilica.x import y' with 'from tplr.x import y'). The public API is unchanged."
)


def _real_name(alias_name: str) -> str:
    return NEW_NAME + alias_name[len(OLD_NAME):]


class _AliasLoader(importlib.abc.Loader):
    """Returns the already-imported ``tplr.<sub>`` module for ``basilica.<sub>``."""

    def __init__(self, real_name: str, real_spec: importlib.machinery.ModuleSpec):
        self._real_name = real_name
        self._real_spec = real_spec

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        module = importlib.import_module(self._real_name)
        self._original_spec = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # Between create_module and exec_module the import system stamps the
        # alias spec onto the module; put the real one back so the module
        # keeps its true identity (reload, __spec__.name, introspection).
        module.__spec__ = getattr(self, "_original_spec", None) or self._real_spec

    # runpy (``python -m basilica.<sub>``) executes the code object itself.
    def get_code(self, fullname: str):
        return self._real_spec.loader.get_code(self._real_name)  # type: ignore[union-attr]

    def is_package(self, fullname: str) -> bool:
        return self._real_spec.submodule_search_locations is not None


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Maps ``basilica.<sub>`` imports onto ``tplr.<sub>``."""

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[ModuleType] = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if not fullname.startswith(OLD_NAME + "."):
            return None
        real_name = _real_name(fullname)
        real_spec = importlib.util.find_spec(real_name)
        if real_spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _AliasLoader(real_name, real_spec),
            is_package=real_spec.submodule_search_locations is not None,
        )


def install_basilica_alias(warn: bool = True, stacklevel: int = 3) -> ModuleType:
    """Alias ``basilica`` (and its submodules) to ``tplr``; return ``tplr``."""
    tplr = importlib.import_module(NEW_NAME)
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        # First, so the default PathFinder never loads a second copy of a
        # submodule from the (aliased) package's __path__.
        sys.meta_path.insert(0, _AliasFinder())
    # Submodules imported before the alias existed are aliased eagerly so
    # ``sys.modules["basilica.x"] is sys.modules["tplr.x"]`` holds already.
    for name, module in list(sys.modules.items()):
        if module is not None and (name == NEW_NAME or name.startswith(NEW_NAME + ".")):
            sys.modules.setdefault(OLD_NAME + name[len(NEW_NAME):], module)
    sys.modules[OLD_NAME] = tplr
    if warn:
        warnings.warn(DEPRECATION_MESSAGE, BasilicaImportDeprecationWarning, stacklevel=stacklevel)
    return tplr
