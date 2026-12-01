"""Loopback-only, single-principal Inkling reference gateway (Python 3.11+)."""

import hmac
import http.client
import json
import os
import re
import stat
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


MODEL = "inkling-2-mini"
PATH = "/v1/chat/completions"
UPSTREAM = ("127.0.0.1", 18125)
MAX_BODY = 4 * 1024 * 1024
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9._~-]{32,128}")


@dataclass(frozen=True)
class Config:
    engine: str
    upstream_model: str
    max_active: int = 10

    def __post_init__(self):
        if self.engine not in ("gr8", "tensorfold"):
            raise ValueError("engine must be gr8 or tensorfold")
        if not isinstance(self.upstream_model, str) or not re.fullmatch(r"[A-Za-z0-9._/-]{1,128}", self.upstream_model):
            raise ValueError("invalid upstream model ID")
        if type(self.max_active) is not int or not 1 <= self.max_active <= 10:
            raise ValueError("max_active must be an integer between 1 and 10")


def load_token(path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and info.st_mode & 0o077):
            raise ValueError("token file must be regular and private (0600 on POSIX)")
        token = file.read(132).rstrip(b"\r\n").decode("ascii")
        if file.read(1) or not TOKEN_PATTERN.fullmatch(token):
            raise ValueError("invalid token file")
        return token


def _unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate key")
        obj[key] = value
    return obj


def prepare(body, config):
    obj = json.loads(body.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.get("model") != MODEL:
        raise ValueError("model must match the published ID")
    messages = obj.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) or any(k in message for k in ("audio", "images", "image_url")):
            raise ValueError("text-only message required")
        parts = message.get("content")
        if not (parts is None or isinstance(parts, str) or (isinstance(parts, list) and all(
            isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in parts
        ))):
            raise ValueError("text-only content required")
    if any(field in obj for field in ("images", "image_url", "audio", "modalities", "id_slot", "slot_id")):
        raise ValueError("unsupported request option")
    if "cache_prompt" in obj and type(obj["cache_prompt"]) is not bool:
        raise ValueError("cache_prompt is not boolean")
    if config.engine == "gr8":
        obj.setdefault("cache_prompt", True)
    obj["model"] = config.upstream_model
    wire = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(wire) > MAX_BODY:
        raise ValueError("forwarded request exceeds size limit")
    return wire


class LocalServer(ThreadingHTTPServer):
    request_queue_size = 8

    def process_request(self, connection, address):
        if not self.connections.acquire(blocking=False):
            try:
                connection.settimeout(0.1)
                connection.sendall(b"HTTP/1.1 503 Service Unavailable\r\nCache-Control: no-store\r\n"
                                   b"Connection: close\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            finally:
                self.shutdown_request(connection)
            return
        try:
            super().process_request(connection, address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, connection, address):
        try:
            connection.settimeout(15)
            super().process_request_thread(connection, address)
        finally:
            self.connections.release()

    def handle_error(self, request, address):
        # A reference process does not log prompts, headers or exception bodies.
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def send_error(self, code, message=None, explain=None):
        self.problem(code, "request_rejected")

    def handle_expect_100(self):
        self.problem(417, "expect_not_supported")
        return False

    def headers_only(self, status, media, length=None, extra=()):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", media)
        self.send_header("X-Content-Type-Options", "nosniff")
        if length is not None:
            self.send_header("Content-Length", str(length))
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()

    def respond(self, status, value, extra=()):
        wire = json.dumps(value, separators=(",", ":")).encode()
        self.headers_only(status, "application/json", len(wire), extra)
        if self.command != "HEAD":
            self.wfile.write(wire)

    def problem(self, status, code, extra=()):
        self.respond(status, {"error": {"message": code, "code": code}}, extra)

    def authorize(self):
        values = self.headers.get_all("Authorization", [])
        if len(values) == 1:
            scheme, _, value = values[0].partition(" ")
            if scheme.lower() == "bearer" and value.isascii() and hmac.compare_digest(value, self.server.token):
                return True
        self.problem(401, "unauthorized", [("WWW-Authenticate", "Bearer")])
        return False

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok"})
        elif self.path == "/v1/models":
            if self.authorize():
                self.respond(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]})
        else:
            self.problem(404, "not_found")

    def do_POST(self):
        if self.path != PATH:
            return self.problem(404, "not_found")
        if not self.authorize():
            return
        if self.headers.get_content_type() != "application/json":
            return self.problem(415, "expected_application_json")
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get_all("Transfer-Encoding") or len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,8}", lengths[0])):
            return self.problem(400, "expected_content_length")
        size = int(lengths[0])
        if size > MAX_BODY:
            return self.problem(413, "body_too_large")
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.problem(400, "incomplete_request")
            body = prepare(raw, self.server.config)
        except TimeoutError:
            return self.problem(408, "read_timeout")
        except (ValueError, RecursionError):
            return self.problem(400, "invalid_chat_request")
        if not self.server.model_slots.acquire(blocking=False):
            return self.problem(503, "model_busy", [("Retry-After", "1")])
        try:
            self.proxy(body)
        finally:
            self.server.model_slots.release()

    def proxy(self, body):
        connection = self.server.connector(*UPSTREAM, timeout=300)
        try:
            try:
                connection.request("POST", PATH, body, {"Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream", "Accept-Encoding": "identity"})
                upstream = connection.getresponse()
            except (OSError, http.client.HTTPException):
                return self.problem(502, "upstream_unavailable")
            media = upstream.getheader("Content-Type", "").partition(";")[0].strip().lower()
            if (not (200 <= upstream.status <= 299 or 400 <= upstream.status <= 599)
                    or media not in ("application/json", "text/event-stream")
                    or upstream.getheader("Content-Encoding", "identity").lower() != "identity"):
                return self.problem(502, "invalid_upstream_response")
            try:
                # Close-delimited HTTP/1.1; do not aggregate or re-encode SSE events.
                self.headers_only(upstream.status, media)
                while chunk := upstream.read1(8192):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (OSError, http.client.HTTPException):
                # Headers already left the process: close instead of injecting an SSE error.
                self.close_connection = True
        finally:
            connection.close()


def make_server(config, token, port=18128, connector=http.client.HTTPConnection):
    if not TOKEN_PATTERN.fullmatch(token):
        raise ValueError("dedicated bearer token required")
    server = LocalServer(("127.0.0.1", port), Handler)
    server.config = config
    server.token = token
    server.connector = connector
    server.model_slots = threading.BoundedSemaphore(config.max_active)
    server.connections = threading.BoundedSemaphore(config.max_active + 4)
    return server


def main():
    try:
        cfg = json.loads(Path(os.environ["INKLING_GATEWAY_CONFIG"]).read_text(encoding="utf-8"),
                         object_pairs_hook=_unique)
        config = Config(**cfg)
        token = load_token(os.environ["INKLING_GATEWAY_TOKEN_FILE"])
        server = make_server(config, token)
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit("Cannot start: check local config, private token file, and loopback port 18128.") from None
    with server:
        print("Inkling reference gateway listening on http://127.0.0.1:18128", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
