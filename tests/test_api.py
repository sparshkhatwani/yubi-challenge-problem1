import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

import pytest

from bondengine import service
from bondengine.server import create_server

TERM = {"issue_date": "2025-01-15", "maturity_date": "2035-01-15", "coupon_rate": 0.07}
PRICE = {"term": TERM, "settlement": "2026-12-07", "clean_price": 98.0}


@pytest.fixture(scope="module")
def port():
    server = create_server("127.0.0.1", 0)
    server.RequestHandlerClass.log_message = lambda *args: None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_port
    server.shutdown()
    server.server_close()


def call(port, method, path, body=None, headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=60)
    if body is not None and not isinstance(body, (str, bytes)):
        body = json.dumps(body)
    default = {"Content-Type": "application/json"} if method == "POST" else {}
    connection.request(method, path, body, default if headers is None else headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def post(port, path, body):
    status, data = call(port, "POST", path, body)
    return status, json.loads(data)


def test_page_health_and_sample(port):
    status, page = call(port, "GET", "/")
    assert status == 200 and b"Bond pricing engine" in page
    assert call(port, "GET", "/api/health")[0] == 200
    status, data = call(port, "GET", "/api/sample")
    assert status == 200 and json.loads(data)["bonds"]


def test_price_over_http_matches_the_library(port):
    status, data = post(port, "/api/price", PRICE)
    assert status == 200
    assert data == service.price(PRICE)
    assert data["clean"] + data["accrued"] == pytest.approx(data["dirty"])


def test_every_sample_bond_prices(port):
    for bond in service.sample()["bonds"]:
        request = {"term": bond["term"], "settlement": "2026-12-07", "yield": 0.07}
        if "index_rate" in bond:
            request["index_rate"] = bond["index_rate"]
        status, data = post(port, "/api/price", request)
        assert status == 200, (bond["name"], data)
        assert bool(data["notes"]) == (bond["term"].get("coupon_type") == "floating")


def test_curve_demand_and_batch(port):
    status, curve = post(port, "/api/curve", {"term": TERM, "clean_price": 98.0})
    assert status == 200 and curve["nodes"] and "z_spread" in curve["bond"]

    request = {"term": TERM, "settlement": "2026-12-07", "quantity": 600}
    status, demand = post(port, "/api/demand", request)
    assert status == 200 and demand["model"]["method"] == "2sls"

    batch = {"bonds": [TERM, TERM], "settlement": "2026-12-07", "clean_prices": [98.0, -500.0]}
    status, data = post(port, "/api/batch", batch)
    assert status == 200
    assert data["status"] == ["OK", "BAD_INPUT"] and data["yield"][1] is None


@pytest.mark.parametrize(
    "path, body",
    [
        ("/api/price", "not json"),
        ("/api/price", "[1, 2]"),
        ("/api/price", {}),
        ("/api/price", PRICE | {"yield": 0.05}),  # both yield and price
        ("/api/price", PRICE | {"surprise": 1}),
        ("/api/price", PRICE | {"clean_price": "98"}),
        ("/api/price", PRICE | {"index_rate": 0.05}),  # not a floater
        ("/api/price", PRICE | {"settlement": "2040-01-01"}),
        ("/api/price", PRICE | {"term": TERM | {"coupon_rate": 7}}),
        ("/api/price", PRICE | {"term": TERM | {"maturity_date": "9999-01-01"}}),
        ("/api/price", PRICE | {"term": TERM | {"amortization": [5]}}),
        ("/api/curve", {"market": {"settlement": "2026-01-01"}}),
        ("/api/demand", {"observations": {"price": [1]}}),
        ("/api/batch", {"bonds": [], "settlement": "2026-12-07", "yields": 0.05}),
        ("/api/price", "[" * 100_000),
    ],
)
def test_bad_requests_get_400_with_a_message(port, path, body):
    status, data = post(port, path, body)
    assert status == 400, data
    assert data["error"]


def test_protocol_errors(port):
    assert call(port, "GET", "/nope")[0] == 404
    assert call(port, "GET", "/../README.md")[0] == 404
    assert call(port, "POST", "/nope", "{}")[0] == 404
    assert call(port, "POST", "/api/price", "{}", {"Content-Type": "text/plain"})[0] == 415
    headers = {"Content-Type": "application/json", "Content-Length": "999999999"}
    assert call(port, "POST", "/api/price", None, headers)[0] == 413
    assert call(port, "GET", "/api/health")[0] == 200  # still serving


def test_concurrent_requests_agree(port):
    batch = {"bonds": [TERM] * 50, "settlement": "2026-12-07", "clean_prices": 98.0}
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: call(port, "POST", "/api/batch", batch), range(40)))
    assert {status for status, _ in results} == {200}
    assert len({data for _, data in results}) == 1
