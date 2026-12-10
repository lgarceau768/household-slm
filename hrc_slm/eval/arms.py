"""Model arms behind a tiny protocol: complete(system, user) -> Completion."""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from hrc_slm.pricing import cost_claude


@dataclass
class Completion:
    text: str
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    cost_usd: float = 0.0


class Arm(Protocol):
    name: str

    def complete(self, system: str, user: str) -> Completion: ...


class ClaudeArm:
    def __init__(self, model: str, client=None, max_tokens: int = 512):
        self.model = model
        self.name = f"claude:{model}"
        self.max_tokens = max_tokens
        self._client = client

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, user: str) -> Completion:
        t0 = time.perf_counter()
        # Opus/Sonnet 5.5 reject temperature and forced tool_choice: control cost via effort.
        resp = self._get_client().messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},
        )
        dt = time.perf_counter() - t0
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        u = resp.usage
        usage = {
            k: getattr(u, k, 0) or 0
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            )
        }
        return Completion(text, usage, dt, cost_claude(self.model, usage))


def _urllib_post(url: str, payload: dict, headers: dict) -> dict:
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


class OpenAICompatArm:
    def __init__(
        self,
        base_url: str,
        model: str = "default",
        http_post: Callable[[str, dict, dict], dict] | None = None,
        max_tokens: int = 256,
        api_key: str | None = None,
        gpu_instance: str | None = None,
        gpu_seconds_per_call: float = 0.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"openai-compat:{self.base_url}"
        self.max_tokens = max_tokens
        self._post = http_post or _urllib_post
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def complete(self, system: str, user: str) -> Completion:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        t0 = time.perf_counter()
        data = self._post(f"{self.base_url}/v1/chat/completions", payload, self._headers)
        dt = time.perf_counter() - t0
        text = data["choices"][0]["message"]["content"] or ""
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        return Completion(text, usage, dt, 0.0)


class FakeArm:
    """Test arm: responder(system, user) -> str | Completion."""

    def __init__(
        self, responder: Callable[[str, str], object], name: str = "fake", cost_per_call: float = 0.0
    ):
        self.responder = responder
        self.name = name
        self.cost_per_call = cost_per_call
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> Completion:
        self.calls.append((system, user))
        r = self.responder(system, user)
        if isinstance(r, Completion):
            return r
        return Completion(str(r), {"input_tokens": 1, "output_tokens": 1}, 0.01, self.cost_per_call)


def make_arm(spec: str) -> Arm:
    kind, _, rest = spec.partition(":")
    if kind == "claude":
        return ClaudeArm(rest)
    if kind == "openai-compat":
        return OpenAICompatArm(rest)
    raise ValueError(f"unknown arm spec {spec!r}")
