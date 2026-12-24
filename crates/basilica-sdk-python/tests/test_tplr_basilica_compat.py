"""The ``basilica`` import name stays a faithful alias of ``tplr``.

The SDK is imported as ``tplr`` (distribution ``tplr-sdk``); ``basilica`` ships
in the same wheel as a deprecated alias (python/basilica.py + tplr._compat).
These tests pin the compatibility contract: same objects, same submodules,
lazy submodule loading, ``python -m basilica.<sub>``, and a DeprecationWarning
that is attributed to the importer and easy to filter.
"""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
import textwrap
import warnings

import pytest

import tplr

# Optional-extra modules whose import may fail without `tplr-sdk[publisher]`.
_OPTIONAL_DEP_ERRORS = (ImportError,)


def _public_submodules() -> list[str]:
    names = []
    for info in pkgutil.walk_packages(tplr.__path__, prefix="tplr."):
        names.append(info.name)
    return sorted(names)


def _import_basilica():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return importlib.import_module("basilica")


def _run(code: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args, "-c", textwrap.dedent(code)] if code else [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_basilica_is_the_tplr_package():
    basilica = _import_basilica()
    assert basilica is tplr
    assert sys.modules["basilica"] is sys.modules["tplr"]


def test_every_public_name_is_the_same_object():
    basilica = _import_basilica()
    assert tplr.__all__, "tplr must declare its public API"
    for name in tplr.__all__:
        assert getattr(basilica, name) is getattr(tplr, name), name


def test_key_surface_is_shared():
    basilica = _import_basilica()
    for name in (
        "TemplarClient",
        "BasilicaClient",
        "deployment",
        "distributed",
        "Deployment",
        "DistributedTraining",
        "ProviderFilter",
        "WorldSize",
        "Volume",
        "TemplarError",
        "BasilicaError",
        "DEFAULT_API_URL",
        "__version__",
    ):
        assert getattr(basilica, name) is getattr(tplr, name), name
    assert basilica.TemplarClient.__module__ == "tplr"


def test_submodule_list_is_not_empty():
    subs = _public_submodules()
    for expected in ("tplr.publisher", "tplr.exceptions", "tplr.decorators", "tplr._basilica", "tplr._pulse.codec"):
        assert expected in subs


@pytest.mark.parametrize("real_name", _public_submodules())
def test_from_basilica_submodule_resolves_to_the_tplr_module(real_name):
    _import_basilica()
    alias_name = "basilica" + real_name[len("tplr"):]
    try:
        real = importlib.import_module(real_name)
    except _OPTIONAL_DEP_ERRORS as e:  # pragma: no cover - depends on extras
        pytest.skip(f"{real_name} needs an optional dependency: {e}")
    alias = importlib.import_module(alias_name)
    assert alias is real
    assert sys.modules[alias_name] is real
    # The real module keeps its identity (the alias must not rename it).
    assert real.__name__ == real_name
    assert real.__spec__ is not None and real.__spec__.name == real_name


def test_from_imports_of_submodule_names():
    _import_basilica()
    from basilica.exceptions import BasilicaError, DeploymentTimeout
    from basilica.publisher import PolicyStorage
    from basilica.decorators import DistributedFunction
    from basilica._basilica import DEFAULT_API_URL
    import tplr.decorators
    import tplr.exceptions
    import tplr.publisher

    assert BasilicaError is tplr.exceptions.BasilicaError
    assert DeploymentTimeout is tplr.exceptions.DeploymentTimeout
    assert PolicyStorage is tplr.publisher.PolicyStorage
    assert DistributedFunction is tplr.decorators.DistributedFunction
    assert DEFAULT_API_URL == tplr.DEFAULT_API_URL


def test_exceptions_raised_by_tplr_are_caught_via_basilica_names():
    _import_basilica()
    from basilica.exceptions import ValidationError as OldValidationError
    from tplr.exceptions import ValidationError

    with pytest.raises(OldValidationError):
        raise ValidationError("x")


def test_monkeypatching_either_name_patches_both(monkeypatch):
    basilica = _import_basilica()
    monkeypatch.setattr(basilica, "DEFAULT_API_URL", "https://example.invalid")
    assert tplr.DEFAULT_API_URL == "https://example.invalid"


def test_unknown_basilica_submodule_still_raises():
    _import_basilica()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("basilica.does_not_exist")


def test_fresh_import_warns_once_attributed_to_the_importer_and_stays_lazy():
    proc = _run(
        """
        import sys, warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import basilica
            import basilica  # cached: no second warning
            from basilica import TemplarClient
        import tplr
        assert basilica is tplr
        assert len(caught) == 1, [str(w.message) for w in caught]
        w = caught[0]
        assert issubclass(w.category, DeprecationWarning)
        assert w.category is tplr.BasilicaImportDeprecationWarning
        assert "import tplr" in str(w.message)
        assert w.filename == "<string>", w.filename
        # submodules are not imported eagerly by the alias
        assert "tplr.publisher" not in sys.modules
        assert "basilica.publisher" not in sys.modules
        print("ok")
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_warning_is_easy_to_silence():
    proc = _run(
        """
        import warnings
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*'basilica' import name")
        import basilica
        from basilica.exceptions import TemplarError
        print("ok")
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_import_tplr_alone_does_not_warn_or_load_the_alias():
    proc = _run(
        """
        import sys, warnings
        warnings.simplefilter("error")
        import tplr
        from tplr.exceptions import TemplarError
        assert "basilica" not in sys.modules
        print("ok")
        """
    )
    assert proc.returncode == 0, proc.stderr


def test_submodules_imported_before_the_alias_are_aliased():
    proc = _run(
        """
        import sys, warnings
        import tplr.exceptions
        warnings.simplefilter("ignore")
        import basilica
        assert sys.modules["basilica.exceptions"] is tplr.exceptions
        import basilica.exceptions as e
        assert e is tplr.exceptions
        print("ok")
        """
    )
    assert proc.returncode == 0, proc.stderr


def test_python_dash_m_basilica_submodule_runs_the_tplr_module():
    proc = _run("", "-W", "ignore", "-m", "basilica.rl_watch", "--help")
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout


# --- Pre-rename class names (BasilicaClient -> TemplarClient, ...) ----------


@pytest.mark.parametrize(
    "module_name, old, new",
    [
        ("tplr", "BasilicaClient", "TemplarClient"),
        ("tplr", "BasilicaError", "TemplarError"),
        ("tplr.exceptions", "BasilicaError", "TemplarError"),
        ("tplr._basilica", "BasilicaClient", "TemplarClient"),
    ],
)
def test_old_class_names_are_the_same_objects(module_name, old, new):
    module = importlib.import_module(module_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert getattr(module, old) is getattr(module, new)


def test_old_class_names_resolve_through_the_basilica_alias_too():
    basilica = _import_basilica()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from basilica import BasilicaClient, BasilicaError
        from basilica.exceptions import BasilicaError as ExcBasilicaError
    assert BasilicaClient is tplr.TemplarClient
    assert BasilicaError is tplr.TemplarError is ExcBasilicaError
    assert basilica.TemplarClient is tplr.TemplarClient


def test_templar_errors_are_caught_by_the_old_base_class():
    from tplr.exceptions import ValidationError

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old_base = tplr.BasilicaError
    with pytest.raises(old_base):
        raise ValidationError("x")
    assert issubclass(tplr.SandboxError, old_base)


def test_old_class_name_warns_and_names_the_replacement():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from tplr import BasilicaClient  # noqa: F401
    assert len(caught) == 1, [str(w.message) for w in caught]
    w = caught[0]
    assert w.category is tplr.BasilicaNameDeprecationWarning
    assert issubclass(w.category, DeprecationWarning)
    assert "TemplarClient" in str(w.message)
    assert w.filename == __file__, w.filename


def test_new_class_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from tplr import TemplarClient, TemplarError  # noqa: F401
        from tplr.exceptions import TemplarError as _  # noqa: F401


def test_unknown_attribute_still_raises_attribute_error():
    import tplr.exceptions

    with pytest.raises(AttributeError):
        tplr.DoesNotExist  # noqa: B018
    with pytest.raises(AttributeError):
        tplr.exceptions.BasilicaDoesNotExist  # noqa: B018


def test_star_import_keeps_the_old_names():
    proc = _run(
        """
        import warnings
        warnings.simplefilter("ignore", DeprecationWarning)
        from tplr import *
        assert BasilicaClient is TemplarClient
        assert BasilicaError is TemplarError
        print("ok")
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
