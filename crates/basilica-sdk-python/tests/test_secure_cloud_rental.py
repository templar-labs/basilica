"""get_rental and stop_rental work for a secure-cloud rental (#4539).

Both call the generic /rentals/{id} routes. The status body is the one the
backend's `bourse_secure_cloud_rentals` suite checks that the API produces.
"""

import json
import multiprocessing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from basilica import BasilicaClient

STATUS = json.loads(
    (Path(__file__).parent / "fixtures" / "secure_cloud_rental_status.json").read_text()
)
RENTAL = STATUS["rental_id"]


def _error(code):
    details = {"code": code, "message": "m", "timestamp": "2026-01-01T00:00:00Z"}
    return {"error": {**details, "retryable": False}}


# What DELETE /rentals/{id} answers, by id
STOPS = {
    RENTAL: (204, None),
    "already-stopped": (404, _error("BASILICA_API_NOT_FOUND")),
    # An API before #4539 answers 404 without a body for a rental it does not have
    "already-stopped-old-api": (404, None),
    "running-cpu": (404, _error("BASILICA_API_NOT_FOUND")),
    "running-cpu-old-api": (404, None),
    "running-gpu": (404, None),
    "running-bourse": (404, None),
    "refused": (400, _error("BASILICA_API_BAD_REQUEST")),
    "broken": (500, _error("BASILICA_API_INTERNAL_ERROR")),
}


def _listed(**ids):
    rental = {
        "name": "box", "rental_id": "r-1", "node_id": "n-1", "container_id": "c-1",
        "state": "Active", "created_at": "2026-01-01T00:00:00Z", "container_image": "img",
        "gpu_specs": [], "has_ssh": False,
        # Secure-cloud lists
        "provider": "cyan", "gpu_type": "h100", "gpu_count": 0, "instance_type": "t",
        "status": "running", "hourly_cost": 1.0, "stopped_at": None,
    }
    return {"rentals": [{**rental, **ids}], "total_count": 1}


# GET /rentals from an API of either age, by the status filter asked for
LISTS = {
    "active": _listed(bourse_provider_id="p-1", miner_id="p-1"),
    "stopped": _listed(miner_id="p-1"),
    None: _listed(miner_id="p-1", rental_id="running-bourse"),
}
SECURE_LISTS = {
    "/v2/secure-cloud/rentals": _listed(rental_id="running-gpu"),
    "/v2/secure-cloud/cpu-rentals": {
        "rentals": _listed(rental_id="running-cpu")["rentals"]
        + _listed(rental_id="r-2", name="running-cpu-old-api")["rentals"],
        "total_count": 2,
    },
}


def _serve(port, seen, no_lists=False):
    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            seen.put((self.command, self.path, self.headers.get("Authorization")))
            path, _, query = self.path.partition("?")
            if self.command == "DELETE":
                status, answer = STOPS[path.rpartition("/")[2]]
            elif path == "/rentals":
                asked = query.lower().rpartition("=")[2] or None
                status, answer = 200, LISTS[asked]
            elif path in SECURE_LISTS and no_lists:
                status, answer = 500, None
            elif path in SECURE_LISTS:
                status, answer = 200, SECURE_LISTS[path]
            else:
                status, answer = 200, STATUS
            body = b"" if answer is None else json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_DELETE = _answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port.put(server.server_port)
    server.serve_forever()


@pytest.fixture(params=[False])
def api(request):
    # A process, not a thread: the SDK holds the GIL while it waits for an answer
    context = multiprocessing.get_context("spawn")
    port, seen = context.Queue(), context.Queue()
    server = context.Process(target=_serve, args=(port, seen, request.param), daemon=True)
    server.start()
    try:
        url = f"http://127.0.0.1:{port.get(timeout=30)}"
        yield BasilicaClient(base_url=url, api_key="test-token"), seen
    finally:
        server.terminate()
        server.join()


def test_gets_and_stops_a_secure_cloud_rental(api):
    client, seen = api
    rental = client.get_rental(RENTAL)
    assert rental.rental_id == RENTAL
    assert rental.ssh_credentials == "ssh 203.0.113.7"
    assert rental.node.id == "shade-instance-1"
    assert client.stop_rental(RENTAL) is None
    assert [seen.get(timeout=5) for _ in range(2)] == [
        ("GET", f"/rentals/{RENTAL}", "Bearer test-token"),
        ("DELETE", f"/rentals/{RENTAL}", "Bearer test-token"),
    ]


@pytest.mark.parametrize("rental", ["already-stopped", "already-stopped-old-api"])
def test_stopping_a_rental_that_is_already_gone_succeeds(api, rental):
    client, _ = api
    assert client.stop_rental(rental) is None


@pytest.mark.parametrize("api", [True], indirect=True)
def test_a_404_is_not_believed_when_the_rentals_cannot_be_listed(api):
    client, _ = api
    with pytest.raises(RuntimeError, match="may still be running"):
        client.stop_rental("already-stopped")


@pytest.mark.parametrize(
    "rental", ["running-cpu", "running-cpu-old-api", "running-gpu", "running-bourse"]
)
def test_a_404_for_a_rental_that_is_still_listed_raises(api, rental):
    client, _ = api
    with pytest.raises(RuntimeError, match="still an active"):
        client.stop_rental(rental)


@pytest.mark.parametrize("rental", ["refused", "broken"])
def test_a_stop_that_may_have_left_the_rental_running_raises(api, rental):
    client, _ = api
    with pytest.raises(Exception):
        client.stop_rental(rental)


@pytest.mark.parametrize("status", ["active", "stopped"])
def test_lists_rentals_from_an_api_that_sends_either_provider_field(api, status):
    client, _ = api
    (rental,) = client.list_rentals(status=status)["rentals"]
    assert rental["bourse_provider_id"] == rental["miner_id"] == "p-1"
