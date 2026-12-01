# Inkling loopback gateway recipe

A small, standalone **reference** gateway for talking to one private Inkling-2-Mini engine from an OpenAI Chat Completions client. It is not a production gateway or an export of an existing deployment. No model weights, credentials, production configuration, logs, or network topology are included.

```text
client → 127.0.0.1:18128 → 127.0.0.1:18125 (gr8 or TensorFold)
```

This process binds only to IPv4 loopback, and its single upstream address and route are fixed in the code. `/health` is local liveness, not GPU readiness. `GET /v1/models` lists the configured public ID `inkling-2-mini`; `POST /v1/chat/completions` requires that exact ID. Both API routes require a dedicated Bearer secret. This is a text-only route; it does not fetch files, follow redirects, forward incoming credentials or cookies, or expose administrative, audio or image-generation APIs. It does not execute tools; messages, tool schema, tool responses, SSE bytes and upstream usage fields pass through, subject to the backend's own support.

## Run

Requires Python **3.11+**; no third-party packages. Commands below use a POSIX shell. Run the engine on the same host, bound to `127.0.0.1:18125`, before starting the gateway. Use the actual model ID reported by the engine's `/v1/models` in the `upstream_model` field. Set `engine` to `gr8` or `tensorfold` to match the process on that port. Do not point the proxy at a public address.

```sh
cp config.example.json config.local.json
# Edit config.local.json if your upstream publishes a different model ID.
python3 - <<'PY'
import os, secrets
with os.fdopen(os.open('.gateway-token', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
    f.write(secrets.token_urlsafe(32) + '\n')
PY
export INKLING_GATEWAY_CONFIG="$PWD/config.local.json"
export INKLING_GATEWAY_TOKEN_FILE="$PWD/.gateway-token"
python3 gateway.py
```

In a second terminal in this directory, test with a short synthetic prompt. The token is read from the file inside Python, not printed or passed on a command line.

```sh
python3 - <<'PY'
import http.client, json
from pathlib import Path
req = {'model': 'inkling-2-mini', 'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
       'max_tokens': 32, 'stream': True, 'stream_options': {'include_usage': True}}
conn = http.client.HTTPConnection('127.0.0.1', 18128, timeout=120)
try:
    conn.request('POST', '/v1/chat/completions', json.dumps(req), {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + Path('.gateway-token').read_text(encoding='ascii').strip(),
    })
    res = conn.getresponse()
    print(res.status, res.getheader('Content-Type'), res.getheader('Cache-Control'))
    for line in iter(res.readline, b''):
        print(line.decode('utf-8'), end='', flush=True)
finally:
    conn.close()
PY
```

For a remote workstation, use a loopback-only encrypted SSH local forward; for example, replace the placeholder login in `ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18128:127.0.0.1:18128 user@server.example`. Keep the dedicated key in a private file or secret store on the client. Never put it in a repository or a shared command log. Do not open a firewall port or disable authentication. The example has a bounded request size and bounded active calls, with fast `503` refusal instead of an unbounded gateway queue.

## Caching: prefix reuse is not replay

| Layer | Policy |
| --- | --- |
| HTTP | No response cache or deduplication; all normal responses carry `Cache-Control: no-store`. |
| gr8 | Adds `cache_prompt: true` when absent; passes an explicit `false` through. Enable and size the real prefix/KV cache in the engine. |
| TensorFold | Does not add `cache_prompt`. The engine manages prompt caching. An explicit `false` is passed through but **is not a reliable isolation or retention control**: do not assume the deployed build treats it as an opt-out. Verify the behavior or disable the engine cache when required. |

Check `usage.prompt_tokens_details.cached_tokens` if the engine reports it. Run a cold request and a follow-up that keeps the system prefix, tool definitions and reasoning profile stable. Record cache hits and end-to-end delay; warm results are not a latency guarantee. A KV cache may reuse shared prefixes across sessions served by the same engine, and a Bearer token here does not create per-session cache partitions. Use independent engine processes if trust boundaries require isolation. Store long-term task state separately from cache.

## Adopting it beside an existing gateway

First stage this separate endpoint. Do not replace an existing default model, vision, image generation, speech, or transcription by copying this example. This recipe rejects both remote and inline image content; if an older client relies on HTTP image URLs, preserving that route requires a separate, explicitly reviewed media policy and compatible engine, not a generic URL-fetch feature in the gateway.

Inventory old aliases and timeouts, then test synthetic requests against candidate changes: auth, default model selection, named fast/thinking profiles, streaming with tools and usage, and an unaffected route. If a distinct compatibility adapter is needed, opt in only the old chat routes you intend to move; keep unrelated consumers separate. Roll back by restoring the prior client base URL or the saved explicit routing configuration. A healthy `/health` alone does not demonstrate inference or compatibility.

## Verify the reference

```sh
python3 -B -m unittest -v
```

Tests bind an ephemeral loopback port and mock the engine; they do not need a model, Internet access, or a real token. This implementation is an example, not a formal security boundary for multiple tenants or a claim of production load capacity.

Companion recipes: [GB10 engine setup](https://github.com/sfproject-afk/gb10-inkling-recipe) · [bb/Pi client setup](https://github.com/sfproject-afk/bb-inkling-recipe). Dependencies, engines and weights from other projects retain their own terms.
