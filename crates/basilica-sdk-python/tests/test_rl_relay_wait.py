"""wait_until_active and the session's Relay condition (backend #3854): a relay the platform cannot run
fails the wait with the platform's reason after a bound, instead of a silent wait for the whole timeout."""

import json

import pytest

from basilica import publisher as pub
from basilica.publisher import PolicyStorage, RelayUnavailable, RlPolicyHandle


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 1.0)


class Core:
    """Revision states and session conditions scripted by the clock."""

    def __init__(self, clock, *, active_at=None, relay=lambda t: None):
        self.clock, self.active_at, self.relay, self.session_reads = clock, active_at, relay, 0

    def rl_get_policy(self, name):
        return json.dumps({"name": name, "effectivePrefix": "p/", "repo": "r", "commit": "c" * 40})

    def rl_get_revision(self, policy, rev):
        active = self.active_at is not None and self.clock.t >= self.active_at
        return json.dumps({"revision": rev, "state": "Active" if active else "Loading"})

    def rl_get_session(self, uid):
        self.session_reads += 1
        c = self.relay(self.clock.t)
        return json.dumps({"sessionUid": uid, "conditions": [c] if c else []})


UNSCHED = {"type": "Relay", "reason": "RelayUnschedulable",
           "message": "the policy's relay pod has not been scheduled for 300s (0/8 nodes are available)"}


def handle(core):
    return RlPolicyHandle(core, "pol", storage=PolicyStorage(bucket="b", endpoint="https://acc.example"))


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(pub.time, "monotonic", c.monotonic)
    monkeypatch.setattr(pub.time, "sleep", c.sleep)
    return c


def test_a_relay_down_for_the_whole_bound_fails_the_wait_with_the_reason(clock):
    core = Core(clock, relay=lambda t: UNSCHED)
    with pytest.raises(RelayUnavailable) as e:
        handle(core).wait_until_active("step-0000", timeout=3600, session="s-1")
    assert e.value.reason == "RelayUnschedulable" and "0/8 nodes" in e.value.detail
    assert "not at fault" in str(e.value)
    assert 300 <= clock.t < 330, "fails at the bound, not at the 3600 s timeout"
    assert core.session_reads <= 25, "the session is read every 15 s, not on every poll"


def test_a_relay_that_recovers_inside_the_bound_does_not_fail(clock):
    # Down for 200 s, then Ready; the revision goes Active at 400 s.
    core = Core(clock, active_at=400, relay=lambda t: UNSCHED if t < 200 else None)
    assert handle(core).wait_until_active("step-0000", timeout=3600, session="s-1")["state"] == "Active"


def test_two_short_outages_do_not_add_up(clock):
    down = lambda t: UNSCHED if (t < 200 or 260 <= t < 460) else None  # noqa: E731
    core = Core(clock, active_at=600, relay=down)
    assert handle(core).wait_until_active("step-0000", timeout=3600, session="s-1")["state"] == "Active"


def test_without_a_session_or_with_the_watch_off_the_wait_is_unchanged(clock):
    core = Core(clock, relay=lambda t: UNSCHED)
    with pytest.raises(pub.BasilicaError, match="did not activate within 900s"):
        handle(core).wait_until_active("step-0000", timeout=900)
    assert core.session_reads == 0
    clock.t = 0.0
    with pytest.raises(pub.BasilicaError, match="did not activate within 900s"):
        handle(core).wait_until_active("step-0000", timeout=900, session="s-1", relay_timeout=0)


def test_a_failing_session_read_never_fails_the_wait(clock):
    class Broken(Core):
        def rl_get_session(self, uid):
            raise ConnectionError("dns")

    core = Broken(clock, active_at=500)
    assert handle(core).wait_until_active("step-0000", timeout=3600, session="s-1")["state"] == "Active"
