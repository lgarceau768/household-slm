"""OpenAI chat-completions client for a SageMaker endpoint (SigV4 via boto3 invoke_endpoint).

Robustness (docs/tech/inference-pipeline.md):
- Timeouts: connect 5 s, read 70 s (SageMaker's own 60 s invoke limit fires first with a clear error).
- botocore's own retries are off; this client retries at most MAX_RETRIES times, with jittered exponential backoff,
  and only on throttling, 5xx and connection failures. It never retries because of what the model said (a
  malformed answer is the model's answer and is scored as such) and never after a read timeout (the request may
  still be running on the GPU).
- Over-long prompts are refused before sending (sampling.ContextTooLong).
- One structured log line per request on the "hrc_slm.serve.requests" logger: lane, endpoint, status, attempts,
  latency and token counts. Never message text, tool arguments or answers (they carry household data).
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid

from hrc_slm.prompts import CHAT_TEMPLATE_KWARGS
from hrc_slm.serve import sampling
from hrc_slm.serve.aws import make_session, resolve_region

log = logging.getLogger("hrc_slm.serve.requests")

RETRY_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailable",
        "ServiceUnavailableException",
        "InternalFailure",
        "InternalServerError",
    }
)
RETRY_HTTP = frozenset({429, 500, 502, 503, 504})
# ModelError (HTTP 424) wraps the container's own status: retry only "busy" answers, not a 4xx/500 from the model.
RETRY_MODEL_STATUS = frozenset({429, 503})
RETRY_EXC_NAMES = frozenset({"EndpointConnectionError", "ConnectTimeoutError", "ConnectionClosedError"})


class InferenceError(RuntimeError):
    """An endpoint call failed after the allowed retries. code/status come from the AWS error when there is one."""

    def __init__(self, message: str, *, code: str = "", status: int | None = None, attempts: int = 1):
        super().__init__(message)
        self.code, self.status, self.attempts = code, status, attempts


def _error_info(exc: Exception) -> tuple[str, int | None, int | None]:
    """(error code, HTTP status, container status for ModelError) of a botocore ClientError, else (class name, ...)."""
    resp = getattr(exc, "response", None)
    if not isinstance(resp, dict):
        return type(exc).__name__, None, None
    code = (resp.get("Error") or {}).get("Code", "") or type(exc).__name__
    status = (resp.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return code, status, resp.get("OriginalStatusCode")


def is_retryable(exc: Exception) -> bool:
    if type(exc).__name__ in RETRY_EXC_NAMES:
        return True
    code, status, model_status = _error_info(exc)
    if code == "ModelError":
        return model_status in RETRY_MODEL_STATUS
    return code in RETRY_CODES or status in RETRY_HTTP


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


# Qwen3.5 / Qwen4 XML tool calls (vLLM parsers qwen3_coder / qwen4), as their chat templates render them:
# <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
XML_TOOL_PARSERS = frozenset({"qwen3_coder", "qwen4"})
_XML_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\n(.*?)</function>\s*</tool_call>", re.DOTALL)
_XML_PARAM = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>\n?", re.DOTALL)
_SCALAR = {"number": float, "integer": int}


def tool_format_for(model: str | None) -> str:
    """ "xml" when the serving profile's vLLM tool parser is an XML one (qwen3_coder, qwen4), else "hermes"."""
    from hrc_slm.serve.sagemaker import DEFAULT_PROFILE, PROFILES

    env = PROFILES[model or DEFAULT_PROFILE].environment
    parser = env.get("OPTION_TOOL_CALL_PARSER") or env.get("SM_VLLM_TOOL_CALL_PARSER")
    return "xml" if parser in XML_TOOL_PARSERS else "hermes"


def _xml_value(raw: str, schema: dict):
    """Type a parameter value by its JSON schema type, as vLLM's XML parsers do. Raises ValueError if it does not fit."""
    typ = schema.get("type")
    if typ == "string" or typ is None or not isinstance(typ, str):
        return raw
    if typ in _SCALAR:
        return _SCALAR[typ](raw.strip())
    if typ == "boolean":
        low = raw.strip().lower()
        if low not in ("true", "false"):
            raise ValueError(f"not a boolean: {raw!r}")
        return low == "true"
    if typ in ("array", "object"):
        v = json.loads(raw)
        if not isinstance(v, list if typ == "array" else dict):
            raise ValueError(f"not an {typ}")
        return v
    return raw


def parse_xml_tool_calls(text: str, tools: list[dict] | None) -> tuple[str, list[dict]] | None:
    """Strict, all-or-nothing parse of leftover Qwen3.5/Qwen4 XML tool calls in message content.

    Returns (text before the first call, OpenAI-style tool_calls), or None (content left as is, so it is graded as a
    format leak / invalid call) when any block is malformed: a <tool_call> that is not a complete block, text after
    the calls, a tool or parameter the request did not offer, a duplicate parameter, or a value that does not fit
    its schema type. Nothing is repaired.
    """
    if not text or "<tool_call>" not in text:
        return None
    props_by_name = {
        t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
        for t in tools or []
        if t.get("function", {}).get("name")
    }
    matches = list(_XML_CALL.finditer(text))
    if not matches or len(matches) != text.count("<tool_call>"):
        return None
    prefix, pos, calls = text[: matches[0].start()], matches[0].start(), []
    for m in matches:
        if text[pos : m.start()].strip():  # prose between calls: not what the templates render
            return None
        pos = m.end()
        name, body = m.group(1).strip(), m.group(2)
        if name not in props_by_name or _XML_PARAM.sub("", body).strip():
            return None
        props, args = props_by_name[name], {}
        for key, raw in _XML_PARAM.findall(body):
            key = key.strip()
            if key not in props or key in args:
                return None
            try:
                args[key] = _xml_value(raw, props[key])
            except ValueError:
                return None
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    if text[pos:].strip():
        return None
    return prefix.strip(), calls


def normalize_response(data: dict, tool_format: str = "hermes", tools: list[dict] | None = None) -> dict:
    """Strip any <think>...</think> block (data["thinking_stripped"] is set when one was found) and ensure
    choices[0].message.tool_calls is populated when the server returned tool-call text instead: Hermes JSON blocks
    for tool_format "hermes" (Qwen3-8B), or strictly parsed XML blocks for "xml" (Qwen3.5 / Qwen4 profiles)."""
    for choice in data.get("choices", []):
        msg = choice.get("message") or {}
        if msg.get("content") and "</think>" in msg["content"]:
            msg["content"] = _THINK.sub("", msg["content"]).strip()
            data["thinking_stripped"] = True
        if not msg.get("tool_calls") and "<tool_call>" in (msg.get("content") or ""):
            if tool_format == "xml":
                parsed = parse_xml_tool_calls(msg["content"], tools)
                content, calls = parsed if parsed else ("", [])
            else:
                content, calls = parse_hermes_tool_calls(msg["content"])
            if calls:
                msg["content"] = content or None
                msg["tool_calls"] = calls
                choice["finish_reason"] = "tool_calls"
    return data


def _log(**fields) -> None:
    log.info(json.dumps({"event": "invoke", **fields}, sort_keys=True))


class SageMakerChatClient:
    # Class-level defaults so tests (and callers) can override per instance.
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 70.0
    max_retries: int = 2
    backoff_s: float = 1.0
    _sleep = staticmethod(time.sleep)

    def __init__(
        self,
        endpoint: str,
        region: str | None = None,
        profile: str | None = None,
        inference_component: str | None = None,
        runtime=None,
        tool_format: str = "hermes",
    ):
        """tool_format: "hermes" (Qwen3-8B) or "xml" (Qwen3.5 / Qwen4); see tool_format_for(model)."""
        if tool_format not in ("hermes", "xml"):
            raise ValueError(f"unknown tool_format {tool_format!r}")
        self.tool_format = tool_format
        self.endpoint = endpoint
        self.inference_component = inference_component
        self.region = region  # resolved lazily (explicit, env, boto3 session, us-east-1)
        self.profile = profile
        self._runtime = runtime

    def _get_runtime(self):
        if self._runtime is None:
            from botocore.config import Config

            cfg = Config(
                connect_timeout=self.connect_timeout_s,
                read_timeout=self.read_timeout_s,
                retries={"mode": "standard", "total_max_attempts": 1},  # retries are ours (see module doc)
            )
            session = make_session(self.profile, resolve_region(self.region))
            self._runtime = session.client("sagemaker-runtime", config=cfg)
        return self._runtime

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = sampling.AGENT.temperature,
        top_p: float | None = sampling.AGENT.top_p,
        max_tokens: int = sampling.AGENT.max_tokens,
        chat_template_kwargs: dict | None = None,
    ) -> dict:
        """Return the OpenAI-style chat completion (dict) for one request.

        Defaults are the agent lane; pass `**sampling.CATEGORIZE.kwargs()` for the categorize lane. Token counts are
        in `usage`; the client adds `latency_s` (wall time including retries) and `attempts`.
        chat_template_kwargs REPLACES the default {"enable_thinking": False} (never merged: the Qwen4 template raises
        when enable_thinking=False is combined with a reasoning_effort); see sagemaker.reasoning_kwargs.
        Raises sampling.ContextTooLong before sending, or InferenceError when the endpoint call fails.
        """
        p = sampling.Sampling(temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        fields = p.request_fields()
        lane = sampling.lane_of(p)
        template_kwargs = dict(chat_template_kwargs or CHAT_TEMPLATE_KWARGS)
        base = {
            "lane": lane,
            "endpoint": self.endpoint,
            "max_tokens": fields["max_tokens"],
            "reasoning": template_kwargs.get("reasoning_effort", "off"),
        }
        est = estimated_tokens(messages, tools, fields["max_tokens"])
        if est > sampling.MAX_CONTEXT_TOKENS:
            _log(**base, status="context_too_long", est_tokens=est, attempts=0)
            raise sampling.ContextTooLong(f"about {est} tokens > {sampling.MAX_CONTEXT_TOKENS}")
        body: dict = {
            "messages": messages,
            **fields,
            "chat_template_kwargs": template_kwargs,
        }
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

        t0 = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self._get_runtime().invoke_endpoint(**kw)
                data = json.loads(resp["Body"].read())
                break
            except Exception as e:  # classified below, re-raised as InferenceError
                code, status, model_status = _error_info(e)
                if is_retryable(e) and attempt <= self.max_retries:
                    self._sleep(random.uniform(0, self.backoff_s * 2 ** (attempt - 1)))
                    continue
                dt = time.perf_counter() - t0
                _log(
                    **base,
                    status="error",
                    error_code=code,
                    http_status=status,
                    attempts=attempt,
                    latency_s=dt,
                )
                detail = f" (container status {model_status})" if model_status else ""
                raise InferenceError(
                    f"{self.endpoint} [{lane}]: {code}{detail} after {attempt} attempt(s): {e}",
                    code=code,
                    status=status,
                    attempts=attempt,
                ) from e
        dt = time.perf_counter() - t0
        data = normalize_response(data, self.tool_format, tools)
        data["latency_s"], data["attempts"] = dt, attempt
        choice = (data.get("choices") or [{}])[0]
        u = data.get("usage") or {}
        _log(
            **base,
            status="ok",
            attempts=attempt,
            latency_s=dt,
            prompt_tokens=u.get("prompt_tokens"),
            completion_tokens=u.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
            n_tool_calls=len((choice.get("message") or {}).get("tool_calls") or []),
            thinking_stripped=bool(data.get("thinking_stripped")),
        )
        return data
