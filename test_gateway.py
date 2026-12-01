import http.client
import json
import secrets
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path

from gateway import Config, load_token, make_server


TOKEN = secrets.token_urlsafe(32)  # synthetic only; generated for the test process
AUTH = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
BODY = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Hi"}]}
SSE = [b'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\n',
       b'data: {"usage":{"prompt_tokens_details":{"cached_tokens":42}}}\n\n', b'data: [DONE]\n\n']


class FakeUpstream:
    status = 200

    def __init__(self, chunks, mime, gate=None):
        self.chunks = iter(chunks)
        self.mime = mime
        self.gate = gate
        self.read_count = 0

    def getheader(self, name, default=None):
        return {"Content-Type": self.mime, "Cache-Control": "public,max-age=3600",
                "Set-Cookie": "synthetic=forbidden"}.get(name, default)

    def read1(self, _):
        if self.read_count == 1 and self.gate is not None and not self.gate.wait(1):
            raise TimeoutError("mock waited for client to observe first chunk")
        self.read_count += 1
        return next(self.chunks, b"")


class RecipeTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.closed = 0
        self.status = 200
        self.fail_connection = False
        self.gate = None
        self.engine = "gr8"
        owner = self

        class FakeConnection:
            def __init__(self, host, port, timeout):
                self.target = host, port

            def request(self, method, path, body, headers):
                owner.calls.append((self.target, method, path, json.loads(body), headers))
                if owner.fail_connection:
                    raise OSError("private upstream detail")

            def getresponse(self):
                stream = owner.calls[-1][3].get("stream")
                response = FakeUpstream(SSE if stream else [b'{"choices":[]}'],
                                        "text/event-stream; charset=utf-8" if stream else "application/json",
                                        owner.gate)
                response.status = owner.status
                return response

            def close(self):
                owner.closed += 1

        self.connector = FakeConnection

    def start(self, max_active=10):
        server = make_server(Config(self.engine, "local-engine-model", max_active), TOKEN, port=0,
                             connector=self.connector)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.port = server.server_address[1]
        return server

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            wire = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
            conn.request(method, path, body=wire, headers=headers or {})
            result = conn.getresponse()
            return result.status, dict(result.getheaders()), result.read()
        finally:
            conn.close()

    def test_auth_before_forwarding_and_health_does_not_contact_backend(self):
        self.start()
        code, headers, payload = self.request("GET", "/health")
        self.assertEqual((code, json.loads(payload)), (200, {"status": "ok"}))
        self.assertEqual(headers["Cache-Control"], "no-store")
        for headers in ({}, {"Authorization": "Bearer wrong", "Content-Type": "application/json"}):
            code, response_headers, _ = self.request("POST", "/v1/chat/completions", b"not json", headers)
            self.assertEqual(code, 401)
            self.assertEqual(response_headers["WWW-Authenticate"], "Bearer")
        self.assertEqual(self.calls, [])

    def test_routes_and_exact_model_have_no_fallback(self):
        self.start()
        code, _, data = self.request("GET", "/v1/models", headers=AUTH)
        self.assertEqual(code, 200)
        self.assertEqual([x["id"] for x in json.loads(data)["data"]], ["inkling-2-mini"])
        for path in ("/v1/images/generations", "/v1/audio/transcriptions", "/admin", "/v1/models?a=1"):
            self.assertEqual(self.request("POST", path, BODY, AUTH)[0], 404)
        self.assertEqual(self.request("POST", "/v1/chat/completions", dict(BODY, model="other"), AUTH)[0], 400)
        self.assertEqual(self.calls, [])

    def test_fixed_target_stream_and_no_secret_forwarding(self):
        self.start()
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        body = dict(BODY, stream=True, stream_options={"include_usage": True}, tools=tools)
        code, headers, data = self.request("POST", "/v1/chat/completions", body,
                                           dict(AUTH, Cookie="synthetic", **{"X-Upstream": "http://example.test/"}))
        self.assertEqual((code, data), (200, b"".join(SSE)))
        self.assertEqual(headers["Content-Type"], "text/event-stream")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertNotIn("Set-Cookie", headers)
        target, method, path, upstream_body, upstream_headers = self.calls.pop()
        self.assertEqual((target, method, path), (("127.0.0.1", 18125), "POST", "/v1/chat/completions"))
        self.assertEqual(upstream_body, dict(body, model="local-engine-model", cache_prompt=True))
        self.assertTrue({"authorization", "cookie", "x-upstream"}.isdisjoint(k.lower() for k in upstream_headers))
        self.assertEqual(self.closed, 1)

    def test_sse_first_event_arrives_before_the_rest_of_the_upstream(self):
        self.start()
        self.gate = threading.Event()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(dict(BODY, stream=True)), AUTH)
            response = conn.getresponse()
            self.assertEqual(response.read(len(SSE[0])), SSE[0])
            self.gate.set()
            self.assertEqual(response.read(), b"".join(SSE[1:]))
        finally:
            self.gate.set()
            conn.close()

    def test_repeated_requests_not_http_cached_and_explicit_cache_opt_out_kept(self):
        self.start()
        body = dict(BODY, cache_prompt=False)
        for _ in range(2):
            self.assertEqual(self.request("POST", "/v1/chat/completions", body, AUTH)[0], 200)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all(call[3]["cache_prompt"] is False for call in self.calls))

    def test_tensorfold_relies_on_backend_cache_configuration(self):
        self.engine = "tensorfold"
        self.start()
        for body in (BODY, dict(BODY, cache_prompt=False)):
            self.assertEqual(self.request("POST", "/v1/chat/completions", body, AUTH)[0], 200)
            self.assertEqual(self.calls[-1][3], dict(body, model="local-engine-model"))

    def test_no_remote_or_inline_image_fetch_and_malformed_body_rejected(self):
        self.start()
        for image in ("http://example.test/image", "data:image/png;base64,AA=="):
            body = dict(BODY, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}])
            self.assertEqual(self.request("POST", "/v1/chat/completions", body, AUTH)[0], 400)
        raw = b'{"model":"other","model":"inkling-2-mini","messages":[]}'
        self.assertEqual(self.request("POST", "/v1/chat/completions", raw, AUTH)[0], 400)
        json_no_type = {"Authorization": AUTH["Authorization"]}
        self.assertEqual(self.request("POST", "/v1/chat/completions", BODY, json_no_type)[0], 415)
        self.assertEqual(self.calls, [])

    def test_bad_upstream_redirect_or_unreachable_is_closed_and_not_leaked(self):
        self.start()
        self.status = 302
        self.assertEqual(self.request("POST", "/v1/chat/completions", BODY, AUTH)[0], 502)
        self.fail_connection = True
        code, headers, data = self.request("POST", "/v1/chat/completions", BODY, AUTH)
        self.assertEqual(code, 502)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertNotIn(b"private upstream detail", data)
        self.assertEqual(self.closed, 2)

    def test_concurrency_limit_refuses_excess_model_work(self):
        # Saturate the model permits to exercise fast refusal; no real inference.
        limited = self.start(max_active=1)
        with limited.model_slots:
            self.assertEqual(self.request("POST", "/v1/chat/completions", BODY, AUTH)[0], 503)
        self.assertEqual(self.calls, [])

    def test_transport_refuses_excess_open_connections(self):
        server = self.start(max_active=1)
        with ExitStack() as stack:
            for _ in range(server.config.max_active + 4):
                stack.enter_context(server.connections)
            status, headers, _ = self.request("GET", "/health")
        self.assertEqual(status, 503)
        self.assertEqual(headers["Cache-Control"], "no-store")

    def test_body_size_and_unsupported_transport_fail_before_upstream(self):
        self.start()
        for headers, status in [({"Content-Length": "4194305"}, 413),
                                ({"Transfer-Encoding": "chunked"}, 400),
                                ({"Expect": "100-continue"}, 417)]:
            actual, result_headers, _ = self.request("POST", "/v1/chat/completions", b"{}", AUTH | headers)
            self.assertEqual(actual, status)
            self.assertEqual(result_headers["Cache-Control"], "no-store")
        self.assertEqual(self.calls, [])

    def test_configuration_rejects_missing_token_and_unknown_engine(self):
        with self.assertRaises(ValueError):
            make_server(Config("gr8", "local-engine-model"), "", port=0)
        with self.assertRaises(ValueError):
            Config("other", "local-engine-model")

    def test_token_loaded_from_file_not_from_public_config(self):
        with tempfile.TemporaryDirectory() as workdir:
            path = Path(workdir) / "test-token"
            path.write_text(TOKEN + "\n", encoding="ascii")
            path.chmod(0o600)
            self.assertEqual(load_token(path), TOKEN)
            path.write_text("invalid", encoding="ascii")
            with self.assertRaises(ValueError):
                load_token(path)


if __name__ == "__main__":
    unittest.main()
