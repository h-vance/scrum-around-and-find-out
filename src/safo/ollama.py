# SPDX-License-Identifier: Apache-2.0
"""A small local-LLM client: a read-only probe, and one generate call.

An endpoint speaks either the native Ollama API or, with `api: openai`, an OpenAI-compatible one (oMLX, LM Studio).

The probe asks `GET /api/tags` (what is installed) and `GET /api/ps` (what is loaded) and nothing else, with a short
timeout. It never calls `/api/generate`, so it can never load a model and evict a resident one. `generate` is only
reached from `safo local run`, after routing has checked the model and the context size against the endpoint's rules.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from safo import netguard
from safo.agentsfile import Endpoint
from pathlib import Path

from safo.bounded import MAX_BYTES, count, loads, number, read_bounded
from safo.errors import ApiError, SafoError

PROBE_TIMEOUT = 3.0


class EndpointUnreachableError(SafoError):
    """The endpoint did not answer: out of range of the LAN, the VPN is off, or the server is down."""

    exit_code = 1


@dataclass(frozen=True)
class Probe:
    endpoint_id: str
    url: str = field(repr=False)
    reachable: bool
    loaded: tuple[str, ...] = ()
    available: tuple[str, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class Generation:
    response: str
    model: str
    eval_count: int
    prompt_eval_count: int
    eval_duration_ns: int
    thinking: str = ""

    @property
    def tokens_per_second(self) -> float | None:
        return round(self.eval_count / (self.eval_duration_ns / 1e9), 1) if self.eval_duration_ns > 0 else None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an error: a prompt must never be replayed to a host the configuration did not name."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class _PinnedHTTP(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(netguard.PinnedHTTPConnection, req)


class _PinnedHTTPS(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(netguard.PinnedHTTPSConnection, req, context=getattr(self, "_context", None))


# No proxy from the environment either: the endpoint is exactly the configured one, reached at a checked address.
def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect, _PinnedHTTP(), _PinnedHTTPS())


class KeyFileError(OSError):
    """The api_key_file is missing, unreadable or empty. The message never carries the path's contents."""


def _token(endpoint: Endpoint) -> str:
    if not endpoint.api_key_file:
        return ""
    try:
        token = read_bounded(Path(endpoint.api_key_file), 4096).decode("utf-8").strip()
    except (OSError, UnicodeDecodeError):
        raise KeyFileError("the api_key_file cannot be read") from None
    if not token or any(c.isspace() for c in token):
        raise KeyFileError("the api_key_file does not hold one token")
    return token


def _request(url: str, *, data: bytes | None, timeout: float, token: str = "") -> Any:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(  # noqa: S310 - the scheme is checked when the endpoint is parsed
        url, data=data, method="POST" if data is not None else "GET", headers=headers
    )
    try:
        with _opener().open(request, timeout=timeout) as response:
            return loads(response.read(MAX_BYTES + 1))
    except urllib.error.URLError as err:
        if isinstance(err.reason, netguard.BlockedDestinationError):
            raise err.reason from None
        raise


def _names(body: Any, key: str) -> tuple[str, ...]:
    rows = body.get(key) if isinstance(body, dict) else None
    return tuple(str(r["name"]) for r in rows or [] if isinstance(r, dict) and "name" in r)


def probe(endpoint: Endpoint, timeout: float = PROBE_TIMEOUT) -> Probe:
    """Reachable, installed models, loaded models. Two GETs (one for `api: openai`); never a generate."""
    try:
        token = _token(endpoint)
        if endpoint.api == "openai":
            listed = _request(f"{endpoint.url}/v1/models", data=None, timeout=timeout, token=token)
            rows = listed.get("data") if isinstance(listed, dict) else None
            ids = tuple(str(r["id"]) for r in rows or [] if isinstance(r, dict) and "id" in r)
            # ponytail: the OpenAI API cannot say what is resident, so every listed model counts as loaded. Fine for
            # a server that loads on request (oMLX); protected models on such an endpoint are not protected.
            return Probe(endpoint.id, endpoint.url, True, ids, ids)
        tags = _request(f"{endpoint.url}/api/tags", data=None, timeout=timeout, token=token)
        ps = _request(f"{endpoint.url}/api/ps", data=None, timeout=timeout, token=token)
    except (OSError, http.client.HTTPException, ValueError) as err:  # URLError, timeouts and resets are OSError
        return Probe(endpoint.id, endpoint.url, False, error=err.__class__.__name__)
    return Probe(endpoint.id, endpoint.url, True, _names(ps, "models"), _names(tags, "models"))


def generate(
    endpoint: Endpoint, model: str, prompt: str, *, think: bool, num_ctx: int, timeout: float, keep_alive: str = ""
) -> Generation:
    """One non-streaming generate. `think` is always sent: a thinking model spends hundreds of tokens."""
    if endpoint.api == "openai":
        return _chat(endpoint, model, prompt, think=think, timeout=timeout)
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "options": {"num_ctx": num_ctx},
    }
    if keep_alive:
        payload["keep_alive"] = keep_alive  # only for an on-demand model: it unloads soon after
    answer = _post(endpoint, "/api/generate", payload, timeout)
    if not isinstance(answer, dict) or "response" not in answer:
        raise ApiError(f"{endpoint.id} sent an answer with no response field")
    try:
        metrics = [count(answer.get(k, 0)) for k in ("eval_count", "prompt_eval_count", "eval_duration")]
    except ValueError:
        raise ApiError(f"{endpoint.id} sent invalid generation metrics") from None
    if not isinstance(answer["response"], str):
        raise ApiError(f"{endpoint.id} sent invalid response type")
    return Generation(
        answer["response"],
        str(answer.get("model", model)),
        metrics[0],
        metrics[1],
        metrics[2],
        str(answer.get("thinking", "") or ""),
    )


def _post(endpoint: Endpoint, path: str, payload: dict[str, Any], timeout: float) -> Any:
    try:
        return _request(f"{endpoint.url}{path}", data=json.dumps(payload).encode(), timeout=timeout, token=_token(endpoint))
    except netguard.BlockedDestinationError:
        raise EndpointUnreachableError(f"{endpoint.id} refused: its destination address is not allowed") from None
    except KeyFileError as err:
        raise EndpointUnreachableError(f"{endpoint.id}: {err}") from None
    except urllib.error.HTTPError as err:
        raise ApiError(f"{endpoint.id} answered {err.code} to the generate request") from None
    except (OSError, http.client.HTTPException) as err:
        raise EndpointUnreachableError(f"{endpoint.id} stopped answering ({err.__class__.__name__})") from None
    except ValueError:
        raise ApiError(f"{endpoint.id} sent an answer that is not JSON") from None


def _chat(endpoint: Endpoint, model: str, prompt: str, *, think: bool, timeout: float) -> Generation:
    """One OpenAI-style chat completion. num_ctx and keep_alive have no meaning here: the server sets both."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": think},  # Qwen-style servers honour it; others ignore it
    }
    answer = _post(endpoint, "/v1/chat/completions", payload, timeout)
    try:
        message = answer["choices"][0]["message"]
        content = message["content"]
        if not isinstance(content, str):
            raise TypeError
    except (KeyError, IndexError, TypeError):
        raise ApiError(f"{endpoint.id} sent an answer with no message content") from None
    usage = answer.get("usage") if isinstance(answer.get("usage"), dict) else {}
    try:
        out_tokens, in_tokens = (count(usage.get(k, 0)) for k in ("completion_tokens", "prompt_tokens"))
        seconds = number(usage.get("generation_duration", 0)) or 0.0  # an oMLX extension; absent elsewhere
    except ValueError:
        raise ApiError(f"{endpoint.id} sent invalid generation metrics") from None
    thinking = message.get("reasoning_content") or message.get("reasoning") or ""
    return Generation(content, str(answer.get("model", model)), out_tokens, in_tokens, int(seconds * 1e9), str(thinking))
