"""OpenAI chat-completions client for a SageMaker endpoint (SigV4 via boto3 invoke_endpoint)."""

from __future__ import annotations

import json
import re
import uuid

from hrc_slm.prompts import CHAT_TEMPLATE_KWARGS
from hrc_slm.serve import sampling
from hrc_slm.serve.aws import make_session, resolve_region


def estimated_tokens(messages: list[dict], tools: list[dict] | None, max_tokens: int) -> int:
    chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools or [], ensure_ascii=False))
    return int(chars / sampling.GUARD_CHARS_PER_TOKEN) + max_tokens


_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def parse_hermes_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Extract Hermes `<tool_call>{"name":..., "arguments":{...}}</tool_call>` blocks.

    Returns (text without the blocks, OpenAI-style tool_calls). Malformed blocks are left in the text.
    """
    calls: list[dict] = []

    def take(m: re.Match) -> str:
        try:
            obj = json.loads(m.group(1))
            name = obj["name"]
        except (ValueError, KeyError, TypeError):
            return m.group(0)
        args = obj.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args)
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
        return ""

    return _TOOL_CALL.sub(take, text or "").strip(), calls


def normalize_response(data: dict) -> dict:
    """Strip any <think>...</think> block (data["thinking_stripped"] is set when one was found) and ensure
    choices[0].message.tool_calls is populated when the server returned Hermes text instead."""
    for choice in data.get("choices", []):
        msg = choice.get("message") or {}
        if msg.get("content") and "</think>" in msg["content"]:
            msg["content"] = _THINK.sub("", msg["content"]).strip()
            data["thinking_stripped"] = True
        if not msg.get("tool_calls") and "<tool_call>" in (msg.get("content") or ""):
            content, calls = parse_hermes_tool_calls(msg["content"])
            if calls:
                msg["content"] = content or None
                msg["tool_calls"] = calls
                choice["finish_reason"] = "tool_calls"
    return data


class SageMakerChatClient:
    def __init__(
        self,
        endpoint: str,
        region: str | None = None,
        profile: str | None = None,
        inference_component: str | None = None,
        runtime=None,
    ):
        self.endpoint = endpoint
        self.inference_component = inference_component
        self.region = region  # resolved lazily (explicit, env, boto3 session, us-east-1)
        self.profile = profile
        self._runtime = runtime

    def _get_runtime(self):
        if self._runtime is None:
            self._runtime = make_session(self.profile, resolve_region(self.region)).client(
                "sagemaker-runtime"
            )
        return self._runtime

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = sampling.AGENT.temperature,
        top_p: float | None = sampling.AGENT.top_p,
        max_tokens: int = sampling.AGENT.max_tokens,
    ) -> dict:
        """Return the OpenAI-style chat completion (dict). Token counts are in `usage`."""
        est = estimated_tokens(messages, tools, max_tokens)
        if est > sampling.MAX_CONTEXT_TOKENS:
            raise sampling.ContextTooLong(f"about {est} tokens > {sampling.MAX_CONTEXT_TOKENS}")
        body: dict = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
        }
        if top_p is not None:
            body["top_p"] = top_p
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        kw = {
            "EndpointName": self.endpoint,
            "ContentType": "application/json",
            "Accept": "application/json",
            "Body": json.dumps(body),
        }
        if self.inference_component:
            kw["InferenceComponentName"] = self.inference_component
        resp = self._get_runtime().invoke_endpoint(**kw)
        return normalize_response(json.loads(resp["Body"].read()))
