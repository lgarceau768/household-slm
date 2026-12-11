"""SageMakerArm: the eval-harness Arm interface (complete(system, user) -> Completion) over a SageMaker endpoint.

Cost accounting: a self-hosted endpoint bills by the hour, not by token. Cost per call is
pricing.GPU_HOURLY[instance] * measured wall seconds of that call. This is the cost of the GPU
time when the endpoint is saturated by serial calls; idle time (and any scale-out) is not
included, which the cost analysis handles separately with the break-even curve.
"""

from __future__ import annotations

import dataclasses
import time
from urllib.parse import parse_qs

from hrc_slm.eval.arms import ChatTurn, Completion, parse_openai_chat_response, to_openai_messages
from hrc_slm.pricing import cost_gpu
from hrc_slm.serve import sampling
from hrc_slm.serve.client import SageMakerChatClient
from hrc_slm.serve.sagemaker import REASONING_MAX_TOKENS, reasoning_kwargs
from hrc_slm.tools.schema import to_openai_tools

DEFAULT_INSTANCE = "ml.g5.2xlarge"


class SageMakerArm:
    def __init__(
        self,
        endpoint: str,
        instance: str = DEFAULT_INSTANCE,
        region: str | None = None,
        profile: str | None = None,
        inference_component: str | None = None,
        client: SageMakerChatClient | None = None,
        params: sampling.Sampling = sampling.CATEGORIZE,
        agent_params: sampling.Sampling = sampling.AGENT,
        reasoning: str = "off",
    ):
        """reasoning: "off" (default: thinking off, the trained setting) or a Qwen4 effort ("low", "high", "xhigh").
        A reasoning arm sends reasoning_kwargs(effort) as chat_template_kwargs instead of enable_thinking=False,
        raises both lanes' max_tokens to REASONING_MAX_TOKENS (thinking tokens count against it; sampling unchanged)
        and is named "...+reasoning-<effort>", which is what result files record."""
        reasoning = reasoning or "off"
        self.template_kwargs = reasoning_kwargs(reasoning)  # validates the effort
        self.reasoning = reasoning
        self.endpoint = endpoint
        self.instance = instance
        self.params = params
        self.agent_params = agent_params
        self._extra: dict = {}
        self.name = f"sagemaker:{endpoint}"
        if reasoning != "off":
            self.params = dataclasses.replace(params, max_tokens=REASONING_MAX_TOKENS)
            self.agent_params = dataclasses.replace(agent_params, max_tokens=REASONING_MAX_TOKENS)
            self._extra = {"chat_template_kwargs": self.template_kwargs}
            self.name += f"+reasoning-{reasoning}"
        self.client = client or SageMakerChatClient(endpoint, region, profile, inference_component)

    def complete(self, system: str, user: str) -> Completion:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        t0 = time.perf_counter()
        data = self.client.chat(messages, **self.params.kwargs(), **self._extra)
        dt = time.perf_counter() - t0
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        return Completion(text, usage, dt, cost_gpu(self.instance, dt))

    def chat(self, system: str, messages: list[dict]) -> ChatTurn:
        """One agent turn: neutral messages + the HRC tool schemas, AGENT sampling, Hermes text normalized."""
        t0 = time.perf_counter()
        data = self.client.chat(
            to_openai_messages(system, messages),
            tools=to_openai_tools(),
            **self.agent_params.kwargs(),
            **self._extra,
        )
        dt = time.perf_counter() - t0
        turn = parse_openai_chat_response(data, dt)
        turn.cost_usd = cost_gpu(self.instance, dt)
        return turn


def make_sagemaker_arm(spec: str, region: str | None = None, profile: str | None = None) -> SageMakerArm:
    """Spec: `sagemaker:<endpoint>[@<component>][?instance=ml.g5.2xlarge&region=..&profile=..&ic=<component>&reasoning=low]`.

    region/profile arguments are defaults (the eval CLI flags); the query string overrides them.

    The `sagemaker:` prefix is optional so make_arm can pass either the full spec or the remainder.
    """
    rest = spec.removeprefix("sagemaker:")
    endpoint, _, query = rest.partition("?")
    endpoint, _, at_component = endpoint.partition("@")
    if not endpoint:
        raise ValueError(f"missing endpoint in arm spec {spec!r}")
    q = {k: v[0] for k, v in parse_qs(query).items()}
    return SageMakerArm(
        endpoint,
        instance=q.get("instance", DEFAULT_INSTANCE),
        region=q.get("region") or region,
        profile=q.get("profile") or profile,
        inference_component=q.get("ic") or at_component or None,
        reasoning=q.get("reasoning", "off"),
    )
