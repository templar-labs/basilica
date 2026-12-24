"""Unit tests for tplr.rl_watch (Templar dashboard UI, metrics parsing, and security)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

try:
    from tplr import rl_watch
except ImportError:
    _mod_path = pathlib.Path(__file__).resolve().parents[1] / "python" / "tplr" / "rl_watch.py"
    _spec = importlib.util.spec_from_file_location("basilica_rl_watch_test", _mod_path)
    assert _spec is not None and _spec.loader is not None
    rl_watch = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = rl_watch
    _spec.loader.exec_module(rl_watch)


SAMPLE_BYOT_GRPO_LINES = [
    json.dumps({
        "t": 983.3,
        "step": 1,
        "reward": 0.109375,
        "served": "step-0000",
        "lag": 0,
        "sync": False,
        "active_wait": None,
        "gen_s": 2.5,
        "train_s": 4.3,
        "pub_s": 21.6,
        "rev_bytes": 7974875,
        "kind": "patch",
        "gap": 0.0082,
        "ratio": 1.0,
        "comp_tokens": 14138,
    }),
    json.dumps({
        "t": 1009.5,
        "step": 2,
        "reward": 0.21875,
        "served": "step-0000",
        "lag": 1,
        "sync": False,
        "active_wait": None,
        "gen_s": 2.7,
        "train_s": 3.7,
        "pub_s": 19.6,
        "rev_bytes": 10871857,
        "kind": "patch",
        "gap": 0.0089,
        "ratio": 1.0,
        "comp_tokens": 15627,
    }),
    json.dumps({
        "t": 1030.1,
        "step": 3,
        "reward": 0.35,
        "served": "step-0001",
        "lag": 1,
        "sync": True,
        "active_wait": 6.5,
        "gen_s": 2.6,
        "train_s": 3.9,
        "pub_s": 14.0,
        "rev_bytes": 10543059,
        "kind": "re-anchor",
        "gap": 0.0086,
        "ratio": 1.0,
        "comp_tokens": 16220,
    }),
    json.dumps({
        "t": 1040.0,
        "step": 3,
        "kind": "eval",
        "set": "cvdp-val",
        "reward": 0.42,
    }),
]


def test_parse_metrics_admits_byot_grpo_revision_kinds_as_step_rows():
    rows, bad = rl_watch.parse_metrics("\n".join(SAMPLE_BYOT_GRPO_LINES))
    assert bad == 0
    assert [r["step"] for r in rows] == [1, 2, 3]
    assert rows[0]["kind"] == "patch"
    assert rows[0]["reward"] == 0.109375
    assert rows[0]["pubS"] == 21.6
    assert rows[2]["kind"] == "re-anchor"
    assert rows[2]["activeWait"] == 6.5


def test_relative_timestamps_never_pollute_start_evidence():
    store = rl_watch.RunStore()
    for line in SAMPLE_BYOT_GRPO_LINES:
        store.add_line(line)
    # All sample rows use relative elapsed seconds (~983-1040s), not Unix epoch.
    assert rl_watch.start_evidence([], store, []) == []

    # A genuine Unix epoch timestamp is accepted.
    epoch_t = 1797115000.0
    store.add_line(json.dumps({"t": epoch_t, "step": 4, "reward": 0.5, "kind": "patch"}))
    ev = rl_watch.start_evidence([], store, [])
    assert any(abs(t - epoch_t) < 1e-3 for t, _kind, _q in ev)


def test_analyze_steps_synthesizes_timings_from_step_rows():
    store = rl_watch.RunStore()
    for line in SAMPLE_BYOT_GRPO_LINES:
        store.add_line(line)
    info = rl_watch.analyze_steps(store, {"planned_steps": 20})
    steps = info["steps"]
    assert [s["step"] for s in steps] == [1, 2, 3]
    assert steps[0]["cls"] == "first"
    assert abs(steps[0]["parts"]["wait"] - 2.5) < 1e-6
    assert abs(steps[0]["parts"]["train"] - 4.3) < 1e-6
    assert abs(steps[0]["parts"]["publish"] - 21.6) < 1e-6
    assert abs(steps[0]["total"] - 28.4) < 1e-6
    assert steps[2]["cls"] == "re-anchor"
    assert abs(steps[2]["parts"]["active"] - 6.5) < 1e-6


def test_scrubber_redacts_tokens_and_secrets():
    scrub = rl_watch._Scrubber(["super-secret-token-123"])
    text = "Bearer abc123 basilica_live_key_999 super-secret-token-123 ?X-Amz-Signature=deadbeef"
    cleaned = scrub.text(text)
    assert "super-secret-token-123" not in cleaned
    assert "basilica_live_key_999" not in cleaned
    assert "deadbeef" not in cleaned


def test_scrubber_redacts_tplr_keys_but_not_identifiers():
    scrub = rl_watch._Scrubber([])
    key = "tplr_Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-"
    cleaned = scrub.text(f"key {key} from tplr_api_url")
    assert key not in cleaned
    assert "tplr_api_url" in cleaned


def test_page_html_includes_templar_theme_and_snapshot_hook():
    html = rl_watch.page_html()
    assert "#FF3A3A" in html
    assert "#101010" in html
    assert "#F5F5F5" in html
    assert 'data-theme="light"' in html
    assert "TEMPLAR // BYOT" in html
    assert 'id="pulsecard"' in html
    assert "ProvisioningNode" not in html or "provision" in html
    assert '<script id="snapshot" type="application/json">null</script>' in html


def test_eval_series_falls_back_to_reward_when_accuracy_absent():
    store = rl_watch.RunStore()
    for line in SAMPLE_BYOT_GRPO_LINES:
        store.add_line(line)
    ev = rl_watch._eval_series(store)
    assert len(ev["evals"]) == 1
    assert ev["evals"][0]["step"] == 3
    assert ev["evals"][0]["accuracy"] == 0.42


def test_watch_http_server_serves_run_and_snapshot():
    now = time.time()
    store = rl_watch.RunStore()
    store.add_line(
        json.dumps({
            "step": 1,
            "t": now - 60,
            "reward": 0.4,
            "lag": 0,
            "gen_s": 2.0,
            "train_s": 5.0,
            "pub_s": 10.0,
            "rev_bytes": 8_000_000,
            "kind": "patch",
        })
    )
    record = {
        "schema": rl_watch.SCHEMA,
        "policy": "unit-test-policy",
        "store": store,
        "events": [],
        "cost_items": [],
        "meta": {"planned_steps": 10},
    }

    class _Src:
        def read(self):
            return record

    page = rl_watch.watch(
        runs=[{"label": "unit-test-policy", "source": _Src()}],
        port=0,
        open_browser=False,
    )
    try:
        page._state.refresh()
        base = page.url.rstrip("/")
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            assert "default-src 'none'" in r.headers.get("Content-Security-Policy", "")
            assert b"TEMPLAR // BYOT" in r.read()

        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
            assert r.status == 200
            payload = json.loads(r.read())
            assert payload["mode"] == "run"
            assert len(payload["runs"]) == 1
            assert len(payload["runs"][0]["steps"]) == 1

        with urllib.request.urlopen(f"{base}/snapshot.html", timeout=5) as r:
            assert r.status == 200
            body = r.read().decode("utf-8")
            assert "unit-test-policy" in body

        try:
            urllib.request.urlopen(f"{base}/does-not-exist", timeout=5)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        page.stop()
