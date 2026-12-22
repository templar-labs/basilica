"""Card funding contract tests against the COMPILED core transport: a real
stdlib HTTP server receives what the Rust client sends.

Requires the built extension; skipped where only the pure-python tree is on
the path.
"""

import asyncio
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

basilica = pytest.importorskip("basilica")
pytest.importorskip("basilica._basilica")

CHECKOUT = "https://checkout.stripe.test/cs_test"
CREATED = {
    "id": "cs_1",
    "checkout_url": CHECKOUT,
    "requested_amount_cents": 2500,
    "status": "pending",
}
SUMMARY = {
    "id": "cs_1",
    "status": "completed",
    "requested_amount_cents": 2500,
    "paid_amount_cents": 2500,
    "checkout_url": CHECKOUT,
    "created_at": "2026-12-20T08:00:00Z",
    "completed_at": "2026-12-20T08:05:51Z",
    "expires_at": "2026-12-20T08:30:00Z",
}


@pytest.fixture()
def api():
    requests, responses = [], []

    class Handler(BaseHTTPRequestHandler):
        def _handle(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            requests.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "key": self.headers.get("Idempotency-Key"),
                    "body": body,
                }
            )
            status, reply = responses.pop(0)
            payload = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = _handle

        def log_message(self, *_):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    client = basilica.BasilicaClient(
        base_url=f"http://127.0.0.1:{httpd.server_address[1]}", api_key="test-key"
    )
    yield client, requests, responses
    httpd.shutdown()
    httpd.server_close()


def test_create_sends_cents_and_the_callers_key(api):
    client, requests, responses = api
    responses.append((200, CREATED))
    assert client.create_card_purchase(25, idempotency_key="order-1") == CREATED
    assert requests == [
        {
            "method": "POST",
            "path": "/card-payments/purchases",
            "auth": "Bearer test-key",
            "key": "order-1",
            "body": {"amount_cents": 2500},
        }
    ]


def test_create_generates_a_fresh_key_per_call(api):
    client, requests, responses = api
    responses.extend([(200, CREATED), (200, CREATED)])
    client.create_card_purchase(25)
    client.create_card_purchase(25)
    first, second = (uuid.UUID(r["key"]) for r in requests)
    assert first != second


@pytest.mark.parametrize("amount", [True, 10.5, "25", None])
def test_create_rejects_a_non_integer_amount_before_the_wire(api, amount):
    client, requests, _ = api
    with pytest.raises(TypeError):
        client.create_card_purchase(amount)
    assert requests == []


@pytest.mark.parametrize("amount", [0, -5])
def test_create_rejects_a_non_positive_amount_before_the_wire(api, amount):
    client, requests, _ = api
    with pytest.raises(ValueError):
        client.create_card_purchase(amount)
    assert requests == []


@pytest.mark.parametrize("key", ["", "  "])
def test_create_rejects_an_empty_key_before_the_wire(api, key):
    client, requests, _ = api
    with pytest.raises(ValueError, match="idempotency_key"):
        client.create_card_purchase(25, idempotency_key=key)
    with pytest.raises(ValueError, match="idempotency_key"):
        asyncio.run(client.create_card_purchase_async(25, key))
    assert requests == []


def test_out_of_range_amount_surfaces_the_servers_reason(api):
    client, _, responses = api
    error = {
        "code": "BASILICA_API_BAD_REQUEST",
        "message": "Bad request: amount_cents must be between 1000 and 500000",
        "timestamp": "2026-12-20T08:00:00Z",
        "retryable": False,
    }
    responses.append((400, {"error": error}))
    with pytest.raises(ValueError, match="between 1000 and 500000"):
        client.create_card_purchase(5)


def test_get_and_list(api):
    client, requests, responses = api
    responses.extend([(200, SUMMARY), (200, {"purchases": [SUMMARY]})])
    assert client.get_card_purchase("cs_1")["status"] == "completed"
    listed = client.list_card_purchases(limit=5, offset=10)
    assert [p["id"] for p in listed["purchases"]] == ["cs_1"]
    assert [r["path"] for r in requests] == [
        "/card-payments/purchases/cs_1",
        "/card-payments/purchases?limit=5&offset=10",
    ]


def test_async_variants(api):
    client, requests, responses = api
    responses.extend([(200, CREATED), (200, SUMMARY), (200, {"purchases": []})])

    async def run():
        created = await client.create_card_purchase_async(25, "order-2")
        fetched = await client.get_card_purchase_async(created["id"])
        return fetched, await client.list_card_purchases_async()

    fetched, listed = asyncio.run(run())
    assert fetched["status"] == "completed"
    assert listed == {"purchases": []}
    assert requests[0]["key"] == "order-2"
