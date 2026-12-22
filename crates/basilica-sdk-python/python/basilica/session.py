"""BYOT rollout-session client (#1666, interface doc steps 5+6).

The SERVING half of the session surface: ``generate()`` speaks the T4
training dialect against the session URL — token IDs in and out, the
engine's logprobs on the sampled tokens, ``revision`` as an assertion,
``servedRevision`` on every result. Pure stdlib (urllib): session traffic
goes to the session's own host, not the platform API, and the base SDK
stays zero-dependency.

The logprobs are the engine's RAW logprobs unless the session says
otherwise (``GenerateResult.logprobs_mode``): the model's log-softmax
before temperature, top-k/top-p/min-p and penalties. They equal the
distribution the tokens were sampled from only at temperature 1 with no
top-k, top-p or min-p and no penalties; at any other setting a trainer
must apply the same transform itself before using them as the behaviour
policy.

The doc's step-6 loop runs verbatim when a publisher handle is attached::

    session = client.rl.open_session(url, token, publisher=handle)
    out = session.generate(token_ids=batch, n=8, seed=step)
    ...
    rev = session.publish(trainer.named_bf16_tensors(), revision=f"step-{step}")

``publish`` / ``publish_anchor`` / ``wait_until_active`` delegate to the
attached :class:`basilica.publisher.RlPolicyHandle`; ``generate`` works
without one.
"""

from __future__ import annotations

import email.utils
import json
import logging
import math
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from basilica.exceptions import BasilicaError


class StaleRevisionError(BasilicaError):
    """The asserted ``revision`` is not what the session serves.

    The doc's contract: re-request on the current revision (the error
    message names it) or omit the assertion to take the newest Active.
    """


class SessionServingError(BasilicaError):
    """The session endpoint refused or failed a generate call."""


class SessionUnavailableError(SessionServingError):
    """The session kept answering with a retryable 503 (a replica draining,
    or an engine fault being repaired) until the retry budget ran out.

    ``error_type`` is the last refusal's type (``SessionDraining``,
    ``EngineFault``, or on a keep session ``RevisionRolledBack`` or
    ``WeightUpdateTimeout``). A subclass of :class:`SessionServingError`, so code
    that catches that keeps working.
    """

    def __init__(self, message: str, error_type: str):
        super().__init__(message)
        self.error_type = error_type


#: 503 refusals the session's consumer uses for conditions that clear on
#: their own: a replica in its preStop drain, a replica whose engine weights
#: match no revision until it reloads an anchor, and on a keep session a
#: request cut by a weight update (an engine fault, a backward move, a
#: timeout; a cut carries no tokens). Generation is safe to resend (seeded,
#: no side effects, an asserted ``revision`` or ``minRevision`` is
#: re-checked).
#: ``EngineStarting``: a keep session's restarted replica that has not yet
#: read which weights its engine holds (consumer G2-M2); it says "retry".
RETRYABLE_503_TYPES = frozenset(
    {"SessionDraining", "EngineFault", "RevisionRolledBack", "WeightUpdateTimeout", "EngineStarting"}
)

#: ``revision_policy`` values: ``"straddle"`` (a keep session's default: a
#: request may continue on newer revisions) or ``"exact"`` (one revision; a
#: weight update waits for the request).
REVISION_POLICIES = ("straddle", "exact")

_log = logging.getLogger(__name__)


class _Unreachable(Exception):
    """The session could not be reached (DNS, connect, reset, timeout),
    raised inside ``_post_json``; retried like a retryable 503."""


class _SpansRequired(SessionServingError):
    """400 ``RevisionSpansRequired``: a keep session refused a request
    without ``return_revision_spans`` before admitting it."""


class _Retryable(Exception):
    """A retryable 503 from the session, raised inside ``_post_json``."""

    def __init__(self, error_type: str, message: str, retry_after: Optional[float]):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.retry_after = retry_after


def _retry_after(e: urllib.error.HTTPError) -> Optional[float]:
    """``Retry-After`` in seconds: either form HTTP allows (delay-seconds or
    an HTTP-date). ``None`` for a missing or unusable value, so the caller
    falls back to its own backoff."""
    value = e.headers.get("Retry-After") if e.headers is not None else None
    if value is None:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when is None or when.tzinfo is None:
            return None
        delay = when.timestamp() - time.time()
    if not math.isfinite(delay):
        return None
    return max(delay, 0.0)


@dataclass(frozen=True)
class RevisionSpan:
    """Output tokens ``[start, end)`` of one choice were sampled by
    ``revision``'s weights (``None``: the base model)."""

    revision: Optional[str]
    start: int
    end: int


@dataclass
class GenerateResult:
    """One generate call's yield, shaped for the trainer.

    Lists are choice-aligned (``len == n × prompts``, prompt-major — the
    engine's own order): ``token_ids[i]`` are the sampled ids for choice
    ``i``, ``logprobs[i]`` the engine's logprobs on exactly those ids (raw
    by default, see the module docstring).

    The opt-in fields stay empty (or None) unless the call asked for them
    and the session's server returns them, so an older server yields the
    same result as before.
    """

    served_revision: Optional[str]
    token_ids: list = field(default_factory=list)
    logprobs: list = field(default_factory=list)
    prompt_token_ids: list = field(default_factory=list)
    finish_reasons: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    #: ``top_logprobs=k``: per choice, one row per sampled token of the k
    #: most likely token ids, most likely first, with the sampled token
    #: appended when it is outside the top k (so a row has k or k+1
    #: entries). ``top_logprobs[i][t][j]`` is the logprob of
    #: ``top_logprob_ids[i][t][j]``.
    top_logprob_ids: list = field(default_factory=list)
    top_logprobs: list = field(default_factory=list)
    #: ``return_prompt_logprobs=True``: per choice, the logprob of each
    #: prompt token given the tokens before it; the first entry is None.
    #: Always raw, whatever the session's logprobs mode.
    prompt_logprobs: list = field(default_factory=list)
    #: ``"raw"`` or ``"processed"``: what ``logprobs`` and ``top_logprobs``
    #: hold. Returned with any opt-in field or ``return_serving_info``.
    logprobs_mode: Optional[str] = None
    #: The replica (pod) that answered.
    replica: Optional[str] = None
    #: That replica's acked state digest for ``served_revision``, when it
    #: has one (None between the steps of a multi-step activation).
    served_state_digest: Optional[str] = None
    #: ``return_routing=True`` (a session with ``serving.routing``): per
    #: choice, the routed experts as base64 ``.npy`` (rows, layers, experts),
    #: one row per position from ``routing_start`` to the last sampled token,
    #: which has none. Decode with ``basilica.routing.decode_routed_experts``;
    #: assemble a multi-turn rollout with ``basilica.routing.RoutingAssembler``.
    routed_experts: list = field(default_factory=list)
    #: The position of the first row, and the sha256 of the prompt's ids
    #: before it (little-endian u32), to check the rows line up.
    routing_start: Optional[int] = None
    routing_prefix_sha256: Optional[str] = None
    #: Keep sessions (``serving.weightUpdate.mode: "keep"``): per choice, the
    #: revisions that sampled its tokens, contiguous from 0 to
    #: ``len(token_ids[i])`` in commit order (checked); empty when the
    #: server sent none (drain sessions, older servers).
    revision_spans: list = field(default_factory=list)
    #: The distinct revisions of all spans, oldest first (``None``: the base
    #: model); empty when the server sent none.
    served_revisions: list = field(default_factory=list)
    #: With ``return_serving_info`` on a keep session: total milliseconds
    #: the request spent frozen in weight updates.
    frozen_ms: Optional[int] = None
    #: The full response body for anything the shaped fields omit.
    raw: dict = field(default_factory=dict)


@dataclass
class ScoreResult:
    """Per-token logprobs of given sequences, from :meth:`RlSessionClient.score`.

    ``logprobs[i][t]`` is the logprob of ``token_ids[i][t]`` given
    ``token_ids[i][:t]`` under ``served_revision``; ``logprobs[i][0]`` is
    None (the first token has no context). Raw log-softmax, whatever the
    session's logprobs mode.
    """

    served_revision: Optional[str]
    token_ids: list = field(default_factory=list)
    logprobs: list = field(default_factory=list)
    replica: Optional[str] = None
    served_state_digest: Optional[str] = None
    usage: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _keep_columns(
    out: dict,
    choices: list,
    token_ids: list,
    *,
    asked: bool,
    min_revision: Optional[str],
    exact: bool,
) -> tuple:
    """``(revision_spans, served_revisions)`` of a response, checked (the
    consumer's own span check, R4, as far as a client can see it). Any
    violation raises :class:`SessionServingError`: tokens whose revision is
    unknown must not reach a trainer."""
    served = out.get("servedRevisions")
    if served is None:
        if asked:
            raise SessionServingError(
                "the session ignored the keep-mode fields (no servedRevisions in its "
                "answer): it is not a keep session (serving.weightUpdate.mode \"keep\") "
                "or its server predates them; on a drain session assert revision= instead"
            )
        if min_revision is not None:
            raise SessionServingError(
                "the session ignored the keep-mode fields (no servedRevisions in its "
                "answer), so minRevision was not checked: its server predates minRevision "
                "on drain sessions; assert revision= instead"
            )
        return [], []
    if (
        not isinstance(served, list)
        or not all(r is None or isinstance(r, str) for r in served)
        or len(set(served)) != len(served)
    ):
        raise SessionServingError(f"malformed servedRevisions: {served!r}")
    if min_revision is not None and (
        None in served or (min_revision in served and served[0] != min_revision)
    ):
        raise SessionServingError(
            f"the session served revisions {served!r}, older than minRevision "
            f"{min_revision!r}"
        )
    raw = [choice.get("revisionSpans") for choice in choices]
    if not asked and not (choices and all(isinstance(r, list) for r in raw)):
        return [], list(served)
    columns = []
    for i, spans in enumerate(raw):
        def bad(why: str) -> SessionServingError:
            return SessionServingError(f"revision spans of choice {i}: {why}: {spans!r}")

        if not isinstance(spans, list):
            raise bad("missing")
        row, at, order = [], 0, 0
        for span in spans:
            if not isinstance(span, dict):
                raise bad("a span is not an object")
            rev, start, end = span.get("revision"), span.get("start"), span.get("end")
            if not (rev is None or isinstance(rev, str)) or not _int(start) or not _int(end):
                raise bad("a span is malformed")
            if start != at or end <= start:
                raise bad(f"not contiguous at {start}..{end} (expected start {at})")
            if rev not in served:
                raise bad(f"revision {rev!r} is not in servedRevisions")
            if served.index(rev) < order:
                raise bad("revisions out of commit order")
            if exact and rev != out.get("servedRevision"):
                raise bad("an exact request straddled revisions")
            order, at = served.index(rev), end
            row.append(RevisionSpan(rev, start, end))
        ids = token_ids[i] if i < len(token_ids) else None
        if isinstance(ids, list) and at != len(ids):
            raise bad(f"spans cover {at} tokens, the choice has {len(ids)}")
        columns.append(row)
    return columns, list(served)


def _is_flat_logprobs(value: Any) -> bool:
    return isinstance(value, list) and all(
        v is None or isinstance(v, (int, float)) for v in value
    )


class RlSessionClient:
    """A rollout session's client: serving always, publishing when a
    :class:`basilica.publisher.RlPolicyHandle` is attached."""

    def __init__(
        self,
        url: str,
        token: str,
        *,
        publisher: Any = None,
        telemetry: Any = None,
        api: Any = None,
        session_uid: Optional[str] = None,
        timeout: float = 1800.0,
        retry_budget_s: float = 300.0,
        weight_update: Optional[dict] = None,
    ):
        if weight_update is not None and not isinstance(weight_update, dict):
            raise ValueError(
                f"weight_update must be the session's serving.weightUpdate dict, "
                f"got {type(weight_update).__name__}"
            )
        #: The session's ``serving.weightUpdate`` (``{"mode", "kv"}``) when
        #: known (``client.rl.open_session(..., session_uid=...)`` reads it);
        #: None: not known, treated as drain until the session says
        #: otherwise (a keep session's ``RevisionSpansRequired``).
        self.weight_update = dict(weight_update) if weight_update is not None else None
        # A keep session refused a request without spans: it is keep.
        self._keep_learned = False
        self._base = url.rstrip("/")
        self._token = token
        self._timeout = timeout
        # Seconds to keep retrying a retryable 503 (then
        # SessionUnavailableError) or an unreachable session (then
        # SessionServingError); 0 raises on the first one.
        self._retry_budget_s = retry_budget_s
        self._publisher = publisher
        self._api = api
        self._session_uid = session_uid
        if telemetry is not None and session_uid and telemetry.session_uid != session_uid:
            raise ValueError("telemetry belongs to a different session")
        self._telemetry = telemetry

    def telemetry_snapshot(self) -> dict:
        """Latest rollout metrics for the trainer's own log call, or an empty dict."""
        return self._telemetry.snapshot() if self._telemetry is not None else {}

    # -- serving (T4 dialect) ---------------------------------------------

    def _is_keep(self) -> bool:
        mode = (self.weight_update or {}).get("mode")
        return mode == "keep" or self._keep_learned

    def _known_drain(self) -> bool:
        return self.weight_update is not None and not self._is_keep()

    def generate(
        self,
        *,
        token_ids: Optional[Sequence] = None,
        prompt: Optional[str] = None,
        n: int = 1,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        revision: Optional[str] = None,
        logprobs: int = 1,
        top_logprobs: Optional[int] = None,
        return_prompt_logprobs: bool = False,
        return_serving_info: bool = False,
        return_routing: bool = False,
        routing_start: Optional[int] = None,
        min_revision: Optional[str] = None,
        revision_policy: Optional[str] = None,
        return_revision_spans: Optional[bool] = None,
        **extra: Any,
    ) -> GenerateResult:
        """Sample from the session (interface doc step 5).

        ``token_ids`` is the training path — one prompt (``[int, ...]``)
        or a batch (``[[int, ...], ...]``); the server never tokenizes.
        ``prompt`` (text) exists for eyeballing only. ``revision`` is an
        ASSERTION: mismatch raises :class:`StaleRevisionError` without
        sampling; omitted, the newest Active serves and
        ``result.served_revision`` says which. ``seed`` makes the batch
        replayable; ``n`` is the GRPO group (same prompt, same revision,
        prefix computed once).

        Opt-in extras (each sent only when set): ``top_logprobs=k`` (0 to
        the session's ``maxLogprobs``, 20 by default, at most 64) fills
        ``top_logprob_ids`` / ``top_logprobs``;
        ``return_prompt_logprobs=True`` fills ``prompt_logprobs``, at the
        cost of a full prefill per prompt (the engine skips prefix-cache
        reads for it), so ask once per GRPO group rather than per sample;
        ``return_serving_info=True`` fills only ``logprobs_mode``,
        ``replica`` and ``served_state_digest``, which the other two also
        fill. ``return_routing=True`` (one prompt of token ids, a session
        created with ``serving.routing``) fills ``routed_experts``,
        ``routing_start`` and ``routing_prefix_sha256``; ``routing_start=N``
        asks for rows from position N (default: the first sampled token).

        Keep sessions (``serving.weightUpdate.mode: "keep"``), where a weight
        update does not wait for requests in flight: ``revision`` checks the
        revision at admission only, and each choice's tokens may come from
        several revisions, named by ``result.revision_spans`` (checked:
        contiguous, covering every token, in commit order; a violation raises
        :class:`SessionServingError`). ``return_revision_spans`` defaults to
        what the session needs: sent on a keep session (which refuses
        requests without it), omitted otherwise; a client that does not
        know the mode learns it from the session's refusal and resends once.
        ``min_revision=R`` refuses (:class:`StaleRevisionError`, nothing
        sampled) unless the replica serves R or a later revision, on keep
        and drain sessions alike (a drain session answers with the one
        revision in ``served_revisions``; a server that ignores the field
        raises :class:`SessionServingError` instead of returning unchecked
        tokens).
        ``revision_policy="exact"`` keeps the request on one revision (a
        weight update waits for it); ``"straddle"`` is the keep default. A
        drain session serves every request on one revision, so the policy is
        not sent there. A request cut by a weight update (503
        ``EngineFault``, ``RevisionRolledBack``, ``WeightUpdateTimeout``,
        no tokens) is retried with the same fields like a draining replica.
        """
        if (token_ids is None) == (prompt is None):
            raise ValueError("pass exactly one of token_ids= or prompt=")
        if revision_policy is not None and revision_policy not in REVISION_POLICIES:
            raise ValueError(
                f"revision_policy must be one of {REVISION_POLICIES}, got {revision_policy!r}"
            )
        if min_revision is not None and (not isinstance(min_revision, str) or not min_revision):
            raise ValueError(f"min_revision must be a revision name, got {min_revision!r}")
        if return_revision_spans is not None and not isinstance(return_revision_spans, bool):
            raise ValueError(
                f"return_revision_spans must be a bool or None, got {return_revision_spans!r}"
            )
        known_drain = self._known_drain()
        body: dict = {
            "n": n,
            "max_tokens": max_tokens,
            "logprobs": logprobs,
            "return_token_ids": True,
        }
        if token_ids is not None:
            ids = list(token_ids)
            # Normalize a single prompt to the batch shape the engine takes.
            body["prompt"] = [ids] if ids and isinstance(ids[0], int) else ids
        else:
            body["prompt"] = prompt
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = seed
        if revision is not None:
            body["revision"] = revision
        if top_logprobs is not None:
            body["top_logprobs"] = top_logprobs
        if return_prompt_logprobs:
            body["return_prompt_logprobs"] = True
        if return_serving_info:
            body["return_serving_info"] = True
        if return_routing:
            body["return_routing"] = True
            if routing_start is not None:
                body["routing_start"] = routing_start
        elif routing_start is not None:
            raise ValueError("routing_start needs return_routing=True")
        if min_revision is not None:
            body["minRevision"] = min_revision
        if revision_policy is not None and not known_drain:
            body["revisionPolicy"] = revision_policy
        if return_revision_spans or (return_revision_spans is None and self._is_keep()):
            body["return_revision_spans"] = True
        body.update(extra)

        try:
            out = self._post_json("/v1/completions", body)
        except _SpansRequired:
            if return_revision_spans is not None or body.get("return_revision_spans"):
                raise
            # Refused before admission: nothing was sampled or billed.
            _log.info("the session updates weights in flight (keep): asking for revision spans")
            self._keep_learned = True
            body["return_revision_spans"] = True
            out = self._post_json("/v1/completions", body)
        result = GenerateResult(
            served_revision=out.get("servedRevision"),
            raw=out,
            usage=out.get("usage") or {},
            logprobs_mode=out.get("logprobsMode"),
            replica=out.get("replica"),
            served_state_digest=out.get("servedStateDigest"),
        )
        choices = out.get("choices") or []
        for choice in choices:
            result.token_ids.append(choice.get("token_ids"))
            result.logprobs.append(choice.get("logprobs"))
            result.prompt_token_ids.append(choice.get("prompt_token_ids"))
            result.finish_reasons.append(choice.get("finish_reason"))
            result.texts.append(choice.get("text"))
        # Opt-in columns: only when every choice carries them, so the
        # lists stay choice-aligned or empty.
        tops = [choice.get("top_logprobs") for choice in choices]
        if choices and all(isinstance(t, dict) for t in tops):
            result.top_logprob_ids = [t.get("ids") for t in tops]
            result.top_logprobs = [t.get("logprobs") for t in tops]
        prompt_lps = [choice.get("prompt_logprobs") for choice in choices]
        # A flat list of numbers; vLLM's own per-token dicts (a caller
        # passing ``prompt_logprobs`` straight through) stay in ``raw``.
        if choices and all(_is_flat_logprobs(p) for p in prompt_lps):
            result.prompt_logprobs = prompt_lps
        routed = [choice.get("routed_experts") for choice in choices]
        if choices and all(isinstance(r, str) for r in routed):
            result.routed_experts = routed
            result.routing_start = out.get("routingStart")
            result.routing_prefix_sha256 = out.get("routingPrefixSha256")
        result.revision_spans, result.served_revisions = _keep_columns(
            out,
            choices,
            result.token_ids,
            asked=bool(body.get("return_revision_spans")),
            min_revision=body.get("minRevision"),
            exact=body.get("revisionPolicy") == "exact",
        )
        frozen = out.get("frozenMs")
        result.frozen_ms = frozen if _int(frozen) else None
        return result

    def score(
        self,
        token_ids: Sequence,
        *,
        revision: Optional[str] = None,
    ) -> ScoreResult:
        """Per-token logprobs of the given sequences under the revision
        the session serves (or ``revision``, asserted as in
        :meth:`generate`).

        ``token_ids`` is one sequence (``[int, ...]``) or a batch. Each
        sequence is scored as a prompt with one throwaway sampled token
        (the engine needs ``max_tokens >= 1``), so the cost is a full
        prefill per sequence: prompt logprobs make the engine skip
        prefix-cache reads, so nothing is reused from earlier requests.
        The logprobs are raw log-softmax whatever the session's mode,
        which makes them comparable with a trainer's own forward pass at
        temperature 1.
        """
        out = self.generate(
            token_ids=token_ids,
            n=1,
            max_tokens=1,
            revision=revision,
            logprobs=0,
            return_prompt_logprobs=True,
        )
        if len(out.prompt_logprobs) != len(out.prompt_token_ids):
            raise SessionServingError(
                "the session returned no prompt logprobs; its server predates "
                "return_prompt_logprobs"
            )
        return ScoreResult(
            served_revision=out.served_revision,
            token_ids=out.prompt_token_ids,
            logprobs=out.prompt_logprobs,
            replica=out.replica,
            served_state_digest=out.served_state_digest,
            usage=out.usage,
            raw=out.raw,
        )

    def _post_json(self, path: str, body: dict) -> dict:
        """POST with retries on the session's retryable 503s (a draining
        replica, an engine fault) and on transport failures (a DNS error, a
        refused or reset connection, a timeout); every other failure raises
        at once. Resending is safe: generation has no side effects, a seed
        replays the same samples, and an asserted revision is re-checked."""
        deadline = time.monotonic() + max(self._retry_budget_s, 0.0)
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._post_json_once(path, body)
            except _Unreachable as u:
                wait = random.uniform(0.5, 1.0) * min(15.0, 2.0 ** (attempt - 1))
                if time.monotonic() + wait > deadline:
                    raise SessionServingError(str(u)) from u.__cause__
                _log.warning(
                    "session request (attempt %d): retrying in %.1fs: %s", attempt, wait, u
                )
                time.sleep(wait)
            except _Retryable as r:
                # Exponential backoff with jitter: ~1, 2, 4 ... 15 s.
                backoff = random.uniform(0.5, 1.0) * min(15.0, 2.0 ** (attempt - 1))
                if r.retry_after is None:
                    wait = backoff
                elif attempt == 1:
                    wait = r.retry_after
                else:
                    # Honour a longer server delay, but never retry a replica
                    # that keeps refusing with a short one in a tight loop.
                    wait = max(r.retry_after, backoff)
                if time.monotonic() + wait > deadline:
                    raise SessionUnavailableError(
                        f"HTTP 503 {r.error_type} after {attempt} attempt(s): {r.message}",
                        r.error_type,
                    ) from r.__cause__
                _log.warning(
                    "session %s (attempt %d): retrying in %.1fs: %s",
                    r.error_type, attempt, wait, r.message,
                )
                time.sleep(wait)

    def _post_json_once(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self._base}{path}",
            data=json.dumps(body).encode(),
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self._token}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            payload = e.read()
            try:
                err = json.loads(payload).get("error") or {}
            except ValueError:
                err = {}
            message = err.get("message") or payload.decode(errors="replace")[:256]
            # The ONE failure trainers branch on gets its own type (doc:
            # "When something fails, the reason says who acts").
            if err.get("type") == "StaleRevision" or e.code == 409:
                raise StaleRevisionError(message) from e
            if e.code == 400 and err.get("type") == "RevisionSpansRequired":
                raise _SpansRequired(f"HTTP 400: {message}") from e
            if e.code == 503 and err.get("type") in RETRYABLE_503_TYPES:
                raise _Retryable(err["type"], message, _retry_after(e)) from e
            raise SessionServingError(f"HTTP {e.code}: {message}") from e
        except urllib.error.URLError as e:
            raise _Unreachable(f"session unreachable: {e.reason}") from e
        except (ConnectionError, TimeoutError) as e:
            # A reset or a read timeout after the request went out (urllib
            # raises these unwrapped while reading the response).
            raise _Unreachable(f"session unreachable: {e!r}") from e

    def trajectory(self, policy: str = "strict") -> "Trajectory":
        """A :class:`Trajectory` over this session."""
        return Trajectory(self, policy=policy)

    # -- publishing (delegates to the attached policy handle) --------------

    def _need_publisher(self) -> Any:
        if self._publisher is None:
            raise BasilicaError(
                "this session has no publisher attached — open it with "
                "client.rl.open_session(url, token, publisher=client.rl.policy(...))"
            )
        return self._publisher

    # -- platform surface (delegates to the RL API when identified) --------

    def _need_api(self) -> Any:
        if self._api is None or self._session_uid is None:
            raise BasilicaError(
                "this session is not identified to the platform — open it with "
                "client.rl.open_session(url, token, session_uid=...) to use "
                "usage()/park()/resume()"
            )
        return self._api

    def usage(self) -> dict:
        """Usage & cost for THIS session (interface doc step 7). Still
        readable after the session is deleted: ``deletedAt`` is set and
        ``final`` turns ``true`` once the draining replicas' last counters
        are in (see ``client.rl.session_usage``)."""
        return self._need_api().session_usage(self._session_uid)

    def park(self) -> dict:
        """Park this session's fleet; the session identity survives."""
        return self._need_api().park_session(self._session_uid)

    def resume(self) -> dict:
        """Resume this parked session on the same lineage."""
        return self._need_api().resume_session(self._session_uid)

    def wait_ready(self, **kwargs: Any) -> dict:
        """Block until this rollout session reaches ``active`` and return its
        session document. Accepts the same arguments as
        :meth:`basilica.rl.RlNamespace.wait_session` (``timeout_s``, ``poll_s``,
        ``on_progress``, ``fail_on_offering_unavailable_s``)."""
        return self._need_api().wait_session(self._session_uid, **kwargs)

    def parked_reason(self) -> Optional[str]:
        """Why this session is parked: ``"idle"`` when the platform parked it
        after its idle threshold (see ``idle_park_after_minutes`` on
        ``create_session``), ``None`` while it runs or when you parked it."""
        return self._need_api().get_session(self._session_uid).get("parkedReason")

    def publish(self, named_tensors, *, revision: str) -> dict:
        return self._need_publisher().publish(named_tensors, revision=revision)

    def publish_anchor(self, named_tensors, *, revision: str) -> dict:
        return self._need_publisher().publish_anchor(named_tensors, revision=revision)

    def wait_until_active(self, revision: str, **kwargs: Any) -> dict:
        """Block until ``revision`` is ``Active`` and return its record. The
        record may not carry ``probes`` yet; see :meth:`revision_probes`."""
        return self._need_publisher().wait_until_active(revision, **kwargs)

    def revision_probes(self, revision: str) -> Optional[dict]:
        """The report-only numerics probes (prefill vs decode k3 per
        replica) for ``revision``, or ``None`` until the first arrives. See
        :meth:`basilica.publisher.RlPolicyHandle.revision_probes`."""
        return self._need_publisher().revision_probes(revision)


@dataclass
class TrajectoryTurn:
    """One turn of a :class:`Trajectory`: the sampled tokens sit at
    ``token_range`` (start inclusive, end exclusive) in the turn's full
    sequence (its prompt followed by its completion), and
    ``served_revision`` generated them (on a keep session: admitted them;
    ``revision_spans`` then names the revision of every token, in positions
    of the full sequence)."""

    turn: int
    token_range: tuple
    served_revision: Optional[str]
    revision_spans: list = field(default_factory=list)


class Trajectory:
    """Records which revision served each turn of one multi-turn rollout.

    Each turn's prompt is the whole history so far (one sequence, ``n``
    is 1), so ``token_range`` positions index the final sequence too.
    ``policy`` decides what happens when the session moves to a new
    revision between turns:

    - ``"strict"``: every turn after the first asserts the first turn's
      revision, so a switch raises :class:`StaleRevisionError` (restart
      the trajectory, or keep what ``turns`` holds).
    - ``"allow_switch"``: no assertion; the switch is recorded and
      ``switches`` lists it.

    On a keep session a turn may straddle a weight update. ``"strict"``
    sends ``revision_policy="exact"`` on every turn, so each turn runs on
    one revision, and raises :class:`StaleRevisionError` if a turn's spans
    still name another (a client that learned the mode on that turn).
    ``"allow_switch"`` records each turn's ``revision_spans``; ``switches``
    compares the turns' admission revisions.

    Example::

        traj = session.trajectory("strict")
        out = traj.generate(token_ids=prompt, max_tokens=256)
        ...
        out = traj.generate(token_ids=prompt + reply + tool_output)
    """

    POLICIES = ("strict", "allow_switch")

    def __init__(self, session: RlSessionClient, policy: str = "strict"):
        if policy not in self.POLICIES:
            raise ValueError(f"policy must be one of {self.POLICIES}, got {policy!r}")
        self._session = session
        self.policy = policy
        self.turns: list = []

    @property
    def pinned_revision(self) -> Optional[str]:
        """The first turn's revision (None before the first turn, or when
        the base model served it)."""
        return self.turns[0].served_revision if self.turns else None

    @property
    def switches(self) -> list:
        """``(turn, from_revision, to_revision)`` for every turn served by
        a different revision than the turn before it."""
        return [
            (cur.turn, prev.served_revision, cur.served_revision)
            for prev, cur in zip(self.turns, self.turns[1:])
            if cur.served_revision != prev.served_revision
        ]

    def generate(self, *, token_ids: Sequence, n: int = 1, **kwargs: Any) -> GenerateResult:
        """One turn: :meth:`RlSessionClient.generate` on one sequence, with
        the pinning policy applied and the turn recorded."""
        ids = list(token_ids)
        if not ids or not all(isinstance(t, int) for t in ids):
            raise ValueError("a trajectory turn takes one sequence of token ids")
        if n != 1:
            raise ValueError("a trajectory is one sequence: n must be 1")
        pinned = self.policy == "strict" and bool(self.turns)
        if pinned:
            want = self.pinned_revision
            if kwargs.get("revision") not in (None, want):
                raise ValueError(
                    f"revision={kwargs['revision']!r} conflicts with the trajectory's "
                    f"pinned revision {want!r}"
                )
            if want is not None:
                kwargs["revision"] = want
        if self.policy == "strict" and self._session._is_keep():
            if kwargs.get("revision_policy") not in (None, "exact"):
                raise ValueError(
                    "a strict trajectory runs every turn on one revision: "
                    f"revision_policy={kwargs['revision_policy']!r} conflicts"
                )
            kwargs["revision_policy"] = "exact"
        out = self._session.generate(token_ids=ids, n=1, **kwargs)
        if pinned and out.served_revision != self.pinned_revision:
            # Only reachable when the first turn ran on the base model,
            # which no assertion can name.
            raise StaleRevisionError(
                f"trajectory pinned to {self.pinned_revision!r} but turn "
                f"{len(self.turns)} was served by {out.served_revision!r}"
            )
        spans = out.revision_spans[0] if out.revision_spans else []
        if self.policy == "strict" and any(
            span.revision != out.served_revision for span in spans
        ):
            raise StaleRevisionError(
                f"turn {len(self.turns)} straddled revisions "
                f"{[span.revision for span in spans]!r}; a strict trajectory needs one"
            )
        completion = out.token_ids[0] if out.token_ids else None
        start = len(ids)
        end = start + len(completion or [])
        self.turns.append(
            TrajectoryTurn(
                len(self.turns),
                (start, end),
                out.served_revision,
                [RevisionSpan(sp.revision, start + sp.start, start + sp.end) for sp in spans],
            )
        )
        return out
