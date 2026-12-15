"""Model arms behind a tiny protocol: complete(system, user) -> Completion."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from hrc_slm.pricing import cost_claude
from hrc_slm.prompts import CHAT_TEMPLATE_KWARGS

BEDROCK_PRICE_NOTE = (
    "Costs use the Anthropic list prices in hrc_slm.pricing, which are the Bedrock on-demand prices of the global "
    "endpoint (checked 2026-12-10, see docs/aws-facts.md). Regional (geo) inference profiles cost about 10% more, "
    "Haiku 5.5 charges more above 100K tokens per request, and batch/priority tiers differ; the AWS Bedrock "
    "pricing page itself did not expose its tables, so treat Bedrock cost as an estimate and reconcile against the "
    "AWS bill."
)
DEFAULT_REGION = "us-east-1"
CLAUDE_PROVIDERS = ("bedrock", "anthropic")
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


@dataclass
class Completion:
    text: str
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    cost_usd: float = 0.0


@dataclass
class ChatTurn:
    """One assistant turn of a tool loop, provider-neutral.

    tool_calls: [{id, name, arguments}]; a call whose arguments could not be parsed carries
    "invalid": "<reason>" and arguments {}. stop_reason: end_turn | tool_use | max_tokens | refusal | other.
    """

    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    cost_usd: float = 0.0


class Arm(Protocol):
    name: str

    def complete(self, system: str, user: str) -> Completion: ...

    # Arms used by the agent loop also implement:
    #   chat(system, messages) -> ChatTurn
    # where messages are neutral OpenAI-style dicts: {role: user|assistant|tool, content, tool_calls?, ...}.


def _resolve_region(region: str | None) -> str:
    return region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or DEFAULT_REGION


def _client_factory(provider: str, region: str | None, profile: str | None):
    """Seam: the only place an Anthropic/Bedrock client is built. Imported lazily."""
    if provider == "bedrock":
        # bedrock-runtime with a cross-region inference profile id: Mantle does not serve the 5.5 models
        # in the operator's account (404, checked 2026-12-10). Claude Code's own AWS_BEARER_TOKEN_BEDROCK
        # belongs to a different account, so it must not leak into these SigV4 calls.
        from anthropic import AnthropicBedrock

        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        return AnthropicBedrock(
            aws_region=_resolve_region(region), aws_profile=profile or os.environ.get("AWS_PROFILE")
        )
    if provider == "anthropic":
        import anthropic

        return anthropic.Anthropic()
    raise ValueError(f"unknown Claude provider {provider!r} (use one of {CLAUDE_PROVIDERS})")


def bare_model(model: str) -> str:
    """'anthropic.claude-sonnet-5-5' -> 'claude-sonnet-5-5' (the pricing-table key)."""
    for p in ("global.", "us.", "eu.", "apac."):
        model = model.removeprefix(p)
    return model.removeprefix("anthropic.")


def _usage_dict(u) -> dict:
    return {k: getattr(u, k, 0) or 0 for k in USAGE_KEYS}


def to_anthropic_messages(messages: list[dict]) -> list[dict]:
    """Neutral messages -> Anthropic. Consecutive tool results become ONE user message (parallel tool_use)."""
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if m.get("is_error"):
                block["is_error"] = True
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif role == "assistant":
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []:
                f = c["function"]
                blocks.append({"type": "tool_use", "id": c["id"], "name": f["name"], "input": f["arguments"]})
            out.append({"role": "assistant", "content": blocks})
        elif role == "user":
            out.append({"role": "user", "content": m["content"]})
        else:
            raise ValueError(f"unexpected message role {role!r}")
    return out


class ClaudeArm:
    """Claude through Amazon Bedrock (default) or the first-party Anthropic API.

    model is the bare name ('claude-sonnet-5-5'); the Bedrock id is 'global.anthropic.' + model.
    """

    def __init__(
        self,
        model: str,
        client=None,
        max_tokens: int = 512,
        provider: str = "bedrock",
        region: str | None = None,
        profile: str | None = None,
        guard=None,
        effort: str = "low",
        agent_max_tokens: int = 2048,
        name: str | None = None,
        json_schema: dict | None = None,
    ):
        if provider not in CLAUDE_PROVIDERS:
            raise ValueError(f"unknown Claude provider {provider!r} (use one of {CLAUDE_PROVIDERS})")
        self.model = bare_model(model)
        self.provider = provider
        self.name = name or f"{provider}:{self.model}"
        self.max_tokens = max_tokens
        self.agent_max_tokens = agent_max_tokens
        self.effort = effort
        self.json_schema = json_schema  # complete() only: enforce this reply schema via structured outputs
        self.guard = guard  # hrc_slm.spend.SpendGuard | None
        self.region, self.profile = region, profile
        self._client = client

    @property
    def api_model(self) -> str:
        # Global inference profile: the cheapest Bedrock rate (regional profiles cost about 10% more).
        prefix = os.environ.get("HRC_BEDROCK_PROFILE_PREFIX", "global.anthropic.")
        return f"{prefix}{self.model}" if self.provider == "bedrock" else self.model

    def _get_client(self):
        if self._client is None:
            self._client = _client_factory(self.provider, self.region, self.profile)
        return self._client

    def _create(self, output_format: dict | None = None, **kw):
        """Guarded API call -> (response, usage, cost, latency). Opus/Sonnet 5.5 reject temperature and
        forced tool_choice: cost is controlled via effort, and tools use the default tool_choice (auto)."""
        if self.guard:
            self.guard.check()
        t0 = time.perf_counter()
        output_config = {"effort": self.effort}
        if output_format:
            output_config["format"] = output_format
        resp = self._get_client().messages.create(model=self.api_model, output_config=output_config, **kw)
        dt = time.perf_counter() - t0
        usage = _usage_dict(resp.usage)
        cost = cost_claude(self.model, usage)
        if self.guard:
            self.guard.record(self.model, usage, cost)
        return resp, usage, cost, dt

    def complete(self, system: str, user: str) -> Completion:
        fmt = {"type": "json_schema", "schema": self.json_schema} if self.json_schema else None
        resp, usage, cost, dt = self._create(
            output_format=fmt,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return Completion(text, usage, dt, cost)

    def chat(self, system: str, messages: list[dict]) -> ChatTurn:
        from hrc_slm.tools.schema import to_anthropic_tools

        resp, usage, cost, dt = self._create(
            max_tokens=self.agent_max_tokens,
            system=system,
            messages=to_anthropic_messages(messages),
            tools=to_anthropic_tools(getattr(self, "tool_pipeline", "v2")),
        )
        text, calls = [], []
        for b in resp.content:
            kind = getattr(b, "type", None)
            if kind == "text":
                text.append(b.text)
            elif kind == "tool_use":
                calls.append({"id": b.id, "name": b.name, "arguments": dict(b.input or {})})
        stop = getattr(resp, "stop_reason", None) or "end_turn"
        if stop not in ("end_turn", "tool_use", "max_tokens", "refusal"):
            stop = "other"
        return ChatTurn("".join(text), calls, stop, usage, dt, cost)


def _urllib_post(url: str, payload: dict, headers: dict) -> dict:
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


_HERMES = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Neutral messages -> OpenAI wire format (tool arguments become JSON strings, is_error is dropped)."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.dumps(c["function"]["arguments"]),
                    },
                }
                for c in m["tool_calls"]
            ]
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _call(i: int, name, raw_args) -> dict:
    """One parsed tool call; unparseable arguments are flagged invalid rather than raised."""
    cid = f"call_{i}"
    args, bad = raw_args, None
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            args, bad = {}, "tool arguments were not valid JSON"
    if args is None:
        args = {}
    if not isinstance(args, dict) and not bad:
        args, bad = {}, "tool arguments must be a JSON object"
    if not isinstance(name, str) or not name:
        name, bad = name if isinstance(name, str) else "", bad or "tool call had no name"
    out = {"id": cid, "name": name, "arguments": args}
    if bad:
        out["invalid"] = bad
    return out


def parse_openai_chat_response(data: dict, latency_s: float = 0.0) -> ChatTurn:
    """OpenAI-style chat completion -> ChatTurn. Falls back to Hermes <tool_call>{...}</tool_call> text
    (what raw Qwen emits when the server does not parse tool calls)."""
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    calls = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        f = c.get("function") or {}
        call = _call(i, f.get("name"), f.get("arguments"))
        if c.get("id"):
            call["id"] = c["id"]
        calls.append(call)
    if not calls and "<tool_call>" in text:
        for i, m in enumerate(_HERMES.findall(text)):
            try:
                obj = json.loads(m)
                calls.append(_call(i, obj.get("name"), obj.get("arguments", obj.get("parameters"))))
            except (ValueError, AttributeError):
                calls.append(
                    {"id": f"call_{i}", "name": "", "arguments": {}, "invalid": "unparseable <tool_call>"}
                )
        text = _HERMES.sub("", text).strip()
    finish = choice.get("finish_reason")
    stop = (
        "tool_use" if calls else {"length": "max_tokens", "content_filter": "refusal"}.get(finish, "end_turn")
    )
    u = data.get("usage") or {}
    usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
    return ChatTurn(text, calls, stop, usage, latency_s, 0.0)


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
            "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
        }
        t0 = time.perf_counter()
        data = self._post(f"{self.base_url}/v1/chat/completions", payload, self._headers)
        dt = time.perf_counter() - t0
        text = data["choices"][0]["message"]["content"] or ""
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        return Completion(text, usage, dt, 0.0)

    def chat(self, system: str, messages: list[dict]) -> ChatTurn:
        from hrc_slm.tools.schema import to_openai_tools

        payload = {
            "model": self.model,
            "messages": to_openai_messages(system, messages),
            "tools": to_openai_tools(getattr(self, "tool_pipeline", "v2")),
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": max(self.max_tokens, 1024),
            "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
        }
        t0 = time.perf_counter()
        data = self._post(f"{self.base_url}/v1/chat/completions", payload, self._headers)
        return parse_openai_chat_response(data, time.perf_counter() - t0)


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


def make_arm(spec: str, *, profile: str | None = None, region: str | None = None, guard=None, **kw) -> Arm:
    """Specs: bedrock:<model> | claude:<model> (alias of bedrock) | anthropic:<model> | openai-compat:<url>
    | sagemaker:<endpoint>[?...] | encoder:<model dir>[?device=cpu]. <model> is bare ('claude-sonnet-5-5'); 'anthropic.claude-...' also works.
    A Claude spec ending in '?json' enforces the categorize reply schema with structured outputs (name gets '+json')."""
    kind, _, rest = spec.partition(":")
    if kind in ("claude", "bedrock", "anthropic"):
        provider = "anthropic" if kind == "anthropic" else "bedrock"
        if rest.endswith("?json"):
            from hrc_slm.prompts import categorize_json_schema

            rest, spec = rest[: -len("?json")], spec[: -len("?json")] + "+json"
            kw.setdefault("json_schema", categorize_json_schema())
        return ClaudeArm(
            rest, provider=provider, region=region, profile=profile, guard=guard, name=spec, **kw
        )
    if kind == "openai-compat":
        return OpenAICompatArm(rest)
    if kind == "sagemaker":
        from hrc_slm.serve.arm import make_sagemaker_arm

        return make_sagemaker_arm(spec, region=region, profile=profile)
    if kind == "encoder":
        from hrc_slm.encoder.arm import make_encoder_arm

        return make_encoder_arm(spec)
    raise ValueError(f"unknown arm spec {spec!r}")
