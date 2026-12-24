"""``TPLR_*`` environment variables, with the pre-rename ``BASILICA_*`` names as fallback."""

from __future__ import annotations

import warnings

import pytest

import tplr
from tplr import _env, _retry, publisher
from tplr._pulse import expctx


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("API_URL", "API_TOKEN", "RETRY_BUDGET_S", "PUBLISH_ENCODE_THREADS", "PULSE_EXPCTX_THREADS"):
        monkeypatch.delenv("TPLR_" + name, raising=False)
        monkeypatch.delenv("BASILICA_" + name, raising=False)


def test_legacy_name():
    assert _env.legacy_name("TPLR_API_TOKEN") == "BASILICA_API_TOKEN"
    with pytest.raises(ValueError):
        _env.legacy_name("BASILICA_API_TOKEN")


@pytest.mark.parametrize(
    "environ, expected, source",
    [
        ({"TPLR_X": "new", "BASILICA_X": "old"}, "new", "TPLR_X"),
        ({"BASILICA_X": "old"}, "old", "BASILICA_X"),
        ({"TPLR_X": "", "BASILICA_X": "old"}, "old", "BASILICA_X"),
        ({"TPLR_X": "new"}, "new", "TPLR_X"),
        ({}, "default", "TPLR_X"),
        ({"BASILICA_X": ""}, "default", "TPLR_X"),
    ],
)
def test_precedence(environ, expected, source):
    assert _env.getenv("TPLR_X", "default", environ=environ) == expected
    assert _env.source_name("TPLR_X", environ=environ) == source


def test_api_url_prefers_tplr(monkeypatch):
    monkeypatch.setenv("TPLR_API_TOKEN", "t")
    monkeypatch.setenv("BASILICA_API_URL", "https://old.invalid")
    assert tplr.TemplarClient().base_url == "https://old.invalid"
    monkeypatch.setenv("TPLR_API_URL", "https://new.invalid")
    assert tplr.TemplarClient().base_url == "https://new.invalid"


def test_retry_budget_reads_both_names(monkeypatch):
    monkeypatch.setenv("BASILICA_RETRY_BUDGET_S", "7")
    assert _retry.retry_budget_s() == 7.0
    monkeypatch.setenv("TPLR_RETRY_BUDGET_S", "3")
    assert _retry.retry_budget_s() == 3.0


def test_publish_knob_warning_names_the_variable_that_was_read(monkeypatch):
    monkeypatch.setenv("BASILICA_PUBLISH_ENCODE_THREADS", "nope")
    with pytest.warns(RuntimeWarning, match="BASILICA_PUBLISH_ENCODE_THREADS"):
        publisher._env_int(publisher.ENCODE_THREADS_ENV, 4, 0)
    monkeypatch.setenv("TPLR_PUBLISH_ENCODE_THREADS", "2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert publisher._env_int(publisher.ENCODE_THREADS_ENV, 4, 0) == 2


def test_pulse_threads_fallback(monkeypatch):
    monkeypatch.setenv("BASILICA_PULSE_EXPCTX_THREADS", "3")
    assert expctx._decode_threads() == 3
    monkeypatch.setenv("TPLR_PULSE_EXPCTX_THREADS", "5")
    assert expctx._decode_threads() == 5


def test_cli_login_directory_moves_from_basilica_to_tplr(monkeypatch, tmp_path):
    old = tmp_path / "basilica"
    old.mkdir()
    (old / "marker").write_text("kept")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    tplr.TemplarClient(base_url="https://example.invalid")  # no key: file-based login

    new = tmp_path / "tplr"
    assert (new / "marker").read_text() == "kept"
    assert old.is_symlink()
    assert (old / "marker").read_text() == "kept"
