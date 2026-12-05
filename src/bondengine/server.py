"""Minimal JSON API and web page on the standard library.

Meant for demonstration and local use. It has no authentication or TLS, so it
binds to the local machine unless told otherwise.
"""

import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from bondengine import service

_PAGE = Path(__file__).with_name("index.html")
_MAX_BODY = 2_000_000
_POST_ROUTES = {
    "/api/price": service.price,
    "/api/curve": service.curve,
    "/api/demand": service.demand,
    "/api/batch": service.batch,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "bondengine"
    sys_version = ""
    timeout = 30  # seconds to receive a request

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(HTTPStatus.OK, _PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._json(HTTPStatus.OK, {"status": "ok"})
        elif self.path == "/api/sample":
            self._json(HTTPStatus.OK, service.sample())
        else:
            self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:
        route = _POST_ROUTES.get(self.path)
        if route is None:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        # Requiring JSON stops other websites posting here with a plain form.
        if self.headers.get_content_type() != "application/json":
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._error(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
        if not 0 <= length <= _MAX_BODY:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request is too large")

        try:
            body = json.loads(self.rfile.read(length))
            self._json(HTTPStatus.OK, route(body))
        except KeyError as error:
            self._error(HTTPStatus.BAD_REQUEST, f"missing field {error}")
        except (ValueError, TypeError, ArithmeticError, RecursionError) as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception:
            logging.exception("request to %s failed", self.path)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "internal error")

    def _json(self, status: HTTPStatus, payload: dict) -> None:
        # allow_nan=False: never emit NaN or Infinity, which are not valid JSON.
        data = json.dumps(payload, allow_nan=False).encode()
        self._send(status, data, "application/json")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def _send(self, status: HTTPStatus, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)
