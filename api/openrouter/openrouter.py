"""OpenRouter stream processing helpers — raw httpx SSE, no OpenAI SDK.

Uses direct HTTP + SSE parsing so we get all OpenRouter-specific fields
(provider, cost, cost_details, reasoning_tokens) that the OpenAI SDK strips.

Sampling and max_tokens go only when the caller set them, or when the app
declares a default for its model (sampling_defaults, e.g. a model card's
recommended sampling). Otherwise nothing is sent: OpenRouter applies the
model author's default parameters, and each provider its own output limit
(a max_tokens above a provider's limit would also route around it).
"""

import asyncio
import json
import logging
import os
import time
from typing import List, Optional, Dict, Any, AsyncGenerator, Type, Union

import httpx
from pydantic import BaseModel, ConfigDict, Field

from inferencesh import BaseApp, File, OutputMeta
from inferencesh.models.llm import (
    LLMDelta,
    LLMInput,
    LLMOutput,
    LLMUsage,
    build_openai_messages,
    build_tools,
    merge_reasoning_details,
    openai_response_format,
    openai_tool_choice,
    output_token_limit,
    sampling_params,
)
from inferencesh.openai import OpenAIChatMixin
from inferencesh.models.output_meta import RawMeta

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# This app's entry in an output's reasoning_state: OpenRouter's
# reasoning_details, merged into whole blocks, sent back as they came.
REASONING_STATE_KEY = "openrouter"

# Seconds of silence (no chunks AND no keep-alive) before we give up.
# OpenRouter sends `: OPENROUTER PROCESSING` keep-alives, so true silence
# means the connection is dead.
STREAM_SILENCE_TIMEOUT = 30

# Provider health: exclude providers with 5-minute uptime below this.
PROVIDER_MIN_UPTIME_5M = 90.0

# Re-check provider health every 5 minutes.
PROVIDER_HEALTH_TTL = 300

MAX_PROVIDER_RETRIES = 3


# ---------------------------------------------------------------------------
# Provider health
# ---------------------------------------------------------------------------

def _slug_from_tag(tag: str) -> str:
    """Extract provider slug from endpoint tag (e.g. 'deepinfra/fp8' -> 'deepinfra')."""
    return tag.split("/")[0] if "/" in tag else tag


async def _fetch_provider_health(model: str) -> Dict[str, Any]:
    """Query OpenRouter endpoints API and return routing config."""
    try:
        async with httpx.AsyncClient(timeout=10) as http:
            resp = await http.get(f"{OPENROUTER_BASE_URL}/models/{model}/endpoints")
            if resp.status_code != 200:
                print(f"Provider health check for {model}: HTTP {resp.status_code}")
                return {}
            endpoints = resp.json().get("data", {}).get("endpoints", [])
            healthy, unhealthy = [], []
            name_to_slug = {}
            context_length = 0
            for ep in endpoints:
                context_length = max(context_length, ep.get("context_length") or 0)
                name = ep.get("provider_name", "")
                tag = ep.get("tag", "")
                slug = _slug_from_tag(tag)
                uptime = ep.get("uptime_last_5m")
                status = ep.get("status", 0)
                name_to_slug[name] = slug
                up_str = f"{uptime:.1f}%" if uptime is not None else "n/a"
                if status < 0 or (uptime is not None and uptime < PROVIDER_MIN_UPTIME_5M):
                    unhealthy.append(slug)
                    print(f"  SKIP {name} ({slug}): status={status} uptime_5m={up_str}")
                else:
                    healthy.append(slug)
                    print(f"  OK   {name} ({slug}): status={status} uptime_5m={up_str}")
            print(f"Provider health for {model}: {len(healthy)} healthy, {len(unhealthy)} deprioritized")
            result: Dict[str, Any] = {"_name_to_slug": name_to_slug}
            if context_length:
                # Largest window any endpoint serves; OpenRouter routes a long
                # prompt to the endpoints that fit it.
                result["_context_length"] = context_length
            # Health is a soft preference: put healthy providers first in `order`
            # and let allow_fallbacks reach the rest. Never use `ignore` here —
            # a hard exclusion covering all endpoints (e.g. the single provider
            # of a small model dipping below the uptime bar) makes OpenRouter
            # reject every request with "All providers have been ignored".
            # `ignore` is reserved for confirmed 429s in the retry loop.
            if healthy:
                result["order"] = healthy + unhealthy
            return result
    except Exception as e:
        print(f"Failed to fetch provider health for {model}: {e}")
        return {}


_health_cache: Dict[str, tuple] = {}


async def get_provider_config(model: str) -> Dict[str, Any]:
    """Return provider routing config with health-ordered providers, TTL cached."""
    now = time.monotonic()
    cached = _health_cache.get(model)
    if cached and cached[0] > now:
        ttl_left = int(cached[0] - now)
        cfg = cached[1]
        print(f"Provider health for {model}: cached ({ttl_left}s ttl) order={cfg.get('order', [])}")
        return cfg
    print(f"Provider health for {model}: checking endpoints...")
    cfg = await _fetch_provider_health(model)
    _health_cache[model] = (now + PROVIDER_HEALTH_TTL, cfg)
    return cfg


# ---------------------------------------------------------------------------
# Caller provider routing
# ---------------------------------------------------------------------------

class ProviderRouting(BaseModel):
    """OpenRouter's provider routing object, sent as given. The common fields
    are typed; any other field OpenRouter accepts (max_price,
    preferred_max_latency, ...) passes through."""
    model_config = ConfigDict(extra="allow")

    order: Optional[List[str]] = Field(default=None, description="Provider slugs to try in this order, e.g. [\"deepinfra\", \"together\"]. Turns OpenRouter's sticky routing off.")
    only: Optional[List[str]] = Field(default=None, description="Provider slugs allowed for the request, e.g. [\"deepinfra\"].")
    ignore: Optional[List[str]] = Field(default=None, description="Provider slugs never used for the request.")
    allow_fallbacks: Optional[bool] = Field(default=None, description="Whether other providers may serve the request when the chosen ones fail. OpenRouter's default: true.")
    sort: Optional[Union[str, Dict[str, Any]]] = Field(default=None, description="Prefer the cheapest, fastest or lowest-latency endpoints: \"price\", \"throughput\" or \"latency\".")
    require_parameters: Optional[bool] = Field(default=None, description="Only use providers that support every parameter in the request.")
    data_collection: Optional[str] = Field(default=None, description="\"deny\" to skip providers that may store data.")
    zdr: Optional[bool] = Field(default=None, description="Only use Zero Data Retention endpoints.")
    quantizations: Optional[List[str]] = Field(default=None, description="Quantization levels allowed, e.g. [\"fp8\"].")


def _caller_provider_routing(input_data) -> Optional[Dict[str, Any]]:
    """The provider object the caller gave, without unset fields; None when
    the caller gave none (the app then routes by provider health)."""
    provider = getattr(input_data, "provider", None)
    if provider is None:
        return None
    if isinstance(provider, BaseModel):
        return provider.model_dump(exclude_none=True)
    return {k: v for k, v in dict(provider).items() if v is not None}


# ---------------------------------------------------------------------------
# Reasoning config
# ---------------------------------------------------------------------------

def get_reasoning_config(input_data) -> Optional[Dict[str, Any]]:
    """Build reasoning config for OpenRouter API."""
    reasoning_effort = getattr(input_data, "reasoning_effort", None)
    reasoning_max_tokens = getattr(input_data, "reasoning_max_tokens", None)
    reasoning_exclude = getattr(input_data, "reasoning_exclude", False)

    reasoning_config = {"exclude": reasoning_exclude}

    if reasoning_effort == "none":
        reasoning_config["effort"] = "none"
    elif reasoning_max_tokens is not None and reasoning_max_tokens > 0:
        reasoning_config["max_tokens"] = reasoning_max_tokens
    elif reasoning_effort:
        reasoning_config["effort"] = reasoning_effort
    else:
        return None
    return reasoning_config


# ---------------------------------------------------------------------------
# Model hooks — transform messages/body before sending
# ---------------------------------------------------------------------------
# Each hook is (predicate, transform) where predicate(model) -> bool and
# transform(body, input_data) -> body. Hooks run in order; first match wins.

def _qwen_nothink_hook(body: Dict[str, Any], input_data) -> Dict[str, Any]:
    """Inject /no_think into the last user message for Qwen models when
    reasoning is disabled. OpenRouter's effort param isn't reliably mapped
    for Qwen — the model-level /no_think tag is authoritative.

    The per-mode sampling the Qwen model card recommends is the app's
    sampling_defaults (see qwen3-32b), not adjusted here.
    """
    reasoning_effort = getattr(input_data, "reasoning_effort", None)
    if reasoning_effort != "none":
        return body

    messages = body.get("messages", [])
    # Find last user message and append /no_think
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str) and "/no_think" not in content:
                msg["content"] = content + " /no_think"
            elif isinstance(content, list):
                # multimodal: append to last text part
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") == "text":
                        if "/no_think" not in part.get("text", ""):
                            part["text"] = part["text"] + " /no_think"
                        break
            break
    return body


# (model_prefix, hook_fn) — checked in order, first match wins
_MODEL_HOOKS = [
    ("qwen/", _qwen_nothink_hook),
]


def _apply_model_hooks(body: Dict[str, Any], input_data, model: str) -> Dict[str, Any]:
    """Apply model-specific hooks to the request body."""
    for prefix, hook in _MODEL_HOOKS:
        if model.startswith(prefix):
            return hook(body, input_data)
    return body


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class ProviderRateLimited(RuntimeError):
    """A specific upstream provider returned 429. Retryable by excluding it."""
    def __init__(self, message: str, provider_slug: str):
        super().__init__(message)
        self.provider_slug = provider_slug


def _provider_name_to_slug(name: str, name_to_slug: Dict[str, str]) -> Optional[str]:
    """Convert a provider display name to its routing slug."""
    if name in name_to_slug:
        return name_to_slug[name]
    return name.lower().replace(" ", "")


def _handle_error_response(
    status_code: int,
    body: Dict[str, Any],
    headers: Dict[str, str],
    name_to_slug: Optional[Dict[str, str]] = None,
    prefix: str = "OpenRouter API",
) -> RuntimeError:
    """Build a descriptive error from an OpenRouter error response."""
    error_obj = body.get("error", {})
    code = error_obj.get("code", status_code)
    msg = error_obj.get("message", f"HTTP {status_code}")
    request_id = headers.get("x-request-id", "")
    gen_id = headers.get("x-generation-id", "")
    provider = headers.get("x-provider", "")

    metadata = error_obj.get("metadata", {})
    provider_name = metadata.get("provider_name", provider or "")

    print(f"{prefix} error: code={code} msg={msg} provider={provider_name} req={request_id} gen={gen_id}")

    # 429 with a known provider → retryable
    if code == 429 and provider_name:
        slug = _provider_name_to_slug(provider_name, name_to_slug or {})
        if slug:
            return ProviderRateLimited(
                f"{prefix} 429 from {provider_name} ({slug}): {msg} [req:{request_id} gen:{gen_id}]",
                provider_slug=slug,
            )

    # Nested provider error
    raw = metadata.get("raw")
    if raw:
        try:
            raw_error = json.loads(raw)
            nested_msg = raw_error.get("error", {}).get("message")
            if nested_msg:
                return RuntimeError(f"{prefix} error ({provider_name}): {nested_msg} [req:{request_id} gen:{gen_id}]")
        except (json.JSONDecodeError, AttributeError):
            pass

    return RuntimeError(f"{prefix} error: {msg} [req:{request_id} gen:{gen_id}]")


# ---------------------------------------------------------------------------
# SSE parsing
# ---------------------------------------------------------------------------

def _parse_sse_chunk(data: Dict[str, Any], state: Dict[str, Any]) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Process a parsed SSE data object and update state.
    Returns (finish_reason, delta_dict). delta_dict is the raw OpenAI
    choices[0].delta mapped to LLMDelta field names, or None if empty."""

    # Capture generation_id from chunk id
    chunk_id = data.get("id")
    if chunk_id and not state.get("generation_id"):
        state["generation_id"] = chunk_id

    # Capture provider (OpenRouter sends this on every chunk)
    provider = data.get("provider")
    if provider:
        state["provider"] = provider

    # Actual versioned model (e.g. qwen/qwen3-32b-04-28 vs requested qwen/qwen3-32b)
    actual_model = data.get("model")
    if actual_model and not state.get("actual_model"):
        state["actual_model"] = actual_model

    # Check for error in chunk
    error = data.get("error")
    if error:
        if isinstance(error, dict):
            code = error.get("code", "")
            msg = error.get("message", "Unknown error")
            provider_name = error.get("metadata", {}).get("provider_name", "")
            detail = f"[{code}] {msg}" if code else msg
            if provider_name:
                detail += f" (provider: {provider_name})"
        else:
            detail = str(error)
        raise RuntimeError(f"OpenRouter mid-stream error: {detail}")

    # Usage (OpenRouter sends in final chunk, includes cost + cost_details)
    usage = data.get("usage")
    if usage:
        if usage.get("prompt_tokens") is not None:
            state["input_tokens"] = usage["prompt_tokens"]
        if usage.get("completion_tokens") is not None:
            state["output_tokens"] = usage["completion_tokens"]
        if usage.get("cost") is not None:
            state["cost_usd"] = usage["cost"]
        cost_details = usage.get("cost_details")
        if cost_details:
            state["cost_details"] = cost_details
        prompt_details = usage.get("prompt_tokens_details")
        if prompt_details:
            state["cached_tokens"] = prompt_details.get("cached_tokens") or 0
            state["cache_write_tokens"] = prompt_details.get("cache_write_tokens") or 0
        completion_details = usage.get("completion_tokens_details")
        if completion_details:
            reasoning_tokens = completion_details.get("reasoning_tokens")
            if reasoning_tokens is not None:
                state["reasoning_tokens"] = reasoning_tokens

    # Choices
    choices = data.get("choices", [])
    if not choices:
        return None, None

    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    native_finish = choice.get("native_finish_reason")
    if native_finish and native_finish != finish_reason:
        state["native_finish_reason"] = native_finish
    delta = choice.get("delta", {})

    # Build LLMDelta-shaped dict from the raw SSE delta
    llm_delta: Dict[str, Any] = {}

    content = delta.get("content")
    if content:
        state["response"] += content
        llm_delta["response"] = content

    reasoning = delta.get("reasoning")
    if reasoning:
        state["reasoning"] += reasoning
        llm_delta["reasoning"] = reasoning

    reasoning_details = delta.get("reasoning_details")
    if reasoning_details:
        state["reasoning_details"] = merge_reasoning_details(state["reasoning_details"] + reasoning_details)

    tool_calls = delta.get("tool_calls")
    if tool_calls:
        for tc in tool_calls:
            _process_tool_call_delta(tc, state["tool_calls"])
        llm_delta["tool_calls"] = tool_calls

    images = delta.get("images")
    if images:
        for img in images:
            url = img.get("image_url", {}).get("url") if isinstance(img, dict) else None
            if url and url not in state["image_urls"]:
                state["image_urls"].append(url)

    if finish_reason == "error":
        raise RuntimeError("OpenRouter stream terminated with finish_reason=error")

    return finish_reason, llm_delta if llm_delta else None


def _process_tool_call_delta(tc: Dict[str, Any], tool_calls: List[Dict[str, Any]]) -> None:
    """Process a tool call delta dict and update tool_calls list in place."""
    tool_id = tc.get("id")
    if tool_id:
        current = next((t for t in tool_calls if t["id"] == tool_id), None)
        if not current:
            current = {"id": tool_id, "type": "function", "function": {"name": "", "arguments": ""}}
            tool_calls.append(current)
    else:
        current = tool_calls[-1] if tool_calls else None

    fn = tc.get("function", {})
    if current and fn:
        if fn.get("name"):
            current["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            current["function"]["arguments"] += fn["arguments"]


# ---------------------------------------------------------------------------
# Output building
# ---------------------------------------------------------------------------

def _create_initial_state() -> Dict[str, Any]:
    return {
        "response": "",
        "reasoning": "",
        "reasoning_details": [],
        "tool_calls": [],
        "image_urls": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }


def _build_output(state: Dict[str, Any]) -> Dict[str, Any]:
    """Build output dict from accumulated state."""
    out = {"response": state["response"]}
    if state["reasoning"]:
        out["reasoning"] = state["reasoning"]
    if state["reasoning_details"]:
        # Sent back on the next turn as the assistant message's
        # reasoning_details (signatures, encrypted reasoning).
        out["reasoning_state"] = {REASONING_STATE_KEY: state["reasoning_details"]}
    if state["tool_calls"]:
        out["tool_calls"] = state["tool_calls"]
    if state["image_urls"]:
        out["images"] = [File(uri=url) for url in state["image_urls"]]

    # Token usage, cache reads and writes included; the token report is built
    # from it. The upstream cost and generation details follow as a raw input.
    meta = OutputMeta()
    if state["input_tokens"] or state["output_tokens"]:
        out["usage"] = LLMUsage(
            prompt_tokens=state["input_tokens"],
            cached_tokens=state["cached_tokens"],
            cache_write_tokens=state["cache_write_tokens"],
            completion_tokens=state["output_tokens"],
            total_tokens=state["input_tokens"] + state["output_tokens"],
            reasoning_tokens=state["reasoning_tokens"],
        )
        meta = OutputMeta.from_llm_usage(out["usage"])

    gen_extra = {}
    if state.get("generation_id"):
        gen_extra["generation_id"] = state["generation_id"]
    if state.get("provider"):
        gen_extra["provider"] = state["provider"]
    if state.get("actual_model"):
        gen_extra["actual_model"] = state["actual_model"]
    if state.get("cost_details"):
        gen_extra["cost_details"] = state["cost_details"]

    cost_usd = state.get("cost_usd")
    if gen_extra or cost_usd is not None:
        cost_cents = (cost_usd * 100) if cost_usd is not None else 0
        meta.inputs.append(RawMeta(cost=cost_cents, extra=gen_extra or None))

    if meta.inputs or meta.outputs:
        out["output_meta"] = meta

    return out


# ---------------------------------------------------------------------------
# Request building
# ---------------------------------------------------------------------------

# OpenRouter refuses a session_id longer than this
# (https://openrouter.ai/docs/guides/best-practices/prompt-caching).
SESSION_ID_MAX_LEN = 256


def _build_request_body(
    input_data,
    model: str,
    provider_routing: Optional[Dict[str, Any]] = None,
    sampling_defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the JSON body for an OpenRouter chat completion request.

    sampling_defaults: what the app declares for its model, sent where the
    caller set nothing.
    """
    messages = build_openai_messages(input_data, file_mode="url", image_mode="url", reasoning_state_key=REASONING_STATE_KEY)
    tools = build_tools(input_data.tools) if input_data.tools else None

    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "stop": ["<end_of_turn>", "<eos>", "<|im_end|>"],
    }
    # The caller's limit, or none: each provider applies its own maximum.
    max_tokens = output_token_limit(input_data, None)
    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    # What the caller set, over the app's declared model defaults; the rest
    # is left to OpenRouter (the model author's default parameters). top_k
    # -1 means "disabled", so it is not sent.
    sampling = sampling_params(input_data, sampling_defaults)
    if sampling.get("top_k", 0) < 0:
        del sampling["top_k"]
    # Stop: merge user-provided stop sequences with built-in ones
    if "stop" in sampling:
        sampling["stop"] = list(set(body["stop"] + sampling["stop"]))
    body.update(sampling)

    if tools:
        body["tools"] = tools
        body["tool_choice"] = openai_tool_choice(input_data.tool_choice)

    response_format = openai_response_format(input_data.response_format)
    if response_format is not None:
        body["response_format"] = response_format

    reasoning_config = get_reasoning_config(input_data)
    if reasoning_config:
        body["reasoning"] = reasoning_config

    caller_routing = _caller_provider_routing(input_data)
    if caller_routing is not None:
        # The caller's routing, as given. An empty object sends none, so
        # OpenRouter's default routing (sticky to a warm prompt cache) applies.
        if caller_routing:
            body["provider"] = caller_routing
    else:
        # Provider routing from live health data
        provider_config: Dict[str, Any] = {"allow_fallbacks": True}
        if provider_routing:
            provider_config.update({k: v for k, v in provider_routing.items() if not k.startswith("_")})
        body["provider"] = provider_config

    # One key per conversation. OpenRouter routes on session_id (sticky to
    # one provider unless provider.order is set) and passes the provider a
    # key derived from it; prompt_cache_key goes to providers that key their
    # prompt cache on it. getattr: an SDK before cache_key has no field.
    cache_key = getattr(input_data, "cache_key", None)
    if cache_key and len(cache_key) <= SESSION_ID_MAX_LEN:
        body["session_id"] = cache_key
        body["prompt_cache_key"] = cache_key

    # Model-specific hooks (e.g. Qwen /no_think injection)
    body = _apply_model_hooks(body, input_data, model)

    return body


# ---------------------------------------------------------------------------
# Main streaming function
# ---------------------------------------------------------------------------

async def stream_completion(
    api_key: str, input_data, model: str, *, with_deltas: bool = False,
    sampling_defaults: Optional[Dict[str, Any]] = None,
) -> AsyncGenerator[Any, None]:
    """Stream a completion from OpenRouter via raw httpx SSE.

    When with_deltas=False (default): yields accumulated output dicts.
    When with_deltas=True: yields (output_dict, delta_dict | None) tuples.
    delta_dict has LLMDelta-shaped keys (response, reasoning, tool_calls).
    """
    routing = await get_provider_config(model)
    # .get, not .pop — routing is the cached dict, popping would drop the
    # name→slug map for every cache hit within the TTL.
    name_to_slug = routing.get("_name_to_slug", {})
    caller_routing = _caller_provider_routing(input_data)

    context_length = routing.get("_context_length")
    context_size = getattr(input_data, "context_size", None)
    if context_length and context_size and context_size > context_length:
        print(f"context_size {context_size} exceeds {model}'s context window {context_length}; an agent compacting against it can overflow the model")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://inference.sh",
        "X-Title": "inference.sh",
    }

    # Retry loop: on 429 from a specific provider, exclude it and retry
    excluded_slugs: List[str] = []
    resp = None

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=STREAM_SILENCE_TIMEOUT, write=10, pool=10)) as http:
        for attempt in range(1, MAX_PROVIDER_RETRIES + 1):
            retry_routing = dict(routing)
            if excluded_slugs:
                ignore = list(set(retry_routing.get("ignore", []) + excluded_slugs))
                order = [s for s in retry_routing.get("order", []) if s not in excluded_slugs]
                retry_routing["ignore"] = ignore
                if order:
                    retry_routing["order"] = order

            body = _build_request_body(input_data, model, provider_routing=retry_routing, sampling_defaults=sampling_defaults)
            sampling = {k: body[k] for k in ("temperature", "top_p", "top_k", "min_p") if k in body}
            print(f"Calling OpenRouter model={model} attempt={attempt} sampling={sampling} provider={body.get('provider', {})}")

            try:
                req = http.build_request("POST", f"{OPENROUTER_BASE_URL}/chat/completions", json=body, headers=headers)
                resp = await asyncio.wait_for(http.send(req, stream=True), timeout=15.0)
            except (asyncio.TimeoutError, httpx.ConnectTimeout, httpx.ReadTimeout):
                if attempt < MAX_PROVIDER_RETRIES:
                    print(f"  Connect timeout on attempt {attempt}/{MAX_PROVIDER_RETRIES}, retrying...")
                    continue
                raise RuntimeError("OpenRouter API connection timed out after retries")

            if resp.status_code != 200:
                error_body = json.loads(await resp.aread())
                resp_headers = dict(resp.headers)
                err = _handle_error_response(resp.status_code, error_body, resp_headers, name_to_slug)
                if isinstance(err, ProviderRateLimited) and attempt < MAX_PROVIDER_RETRIES:
                    await resp.aclose()
                    # Only exclude the provider if that leaves at least one
                    # alternative. Excluding the sole provider of a model turns
                    # a truthful 429 into OpenRouter's misleading "All providers
                    # have been ignored" — back off and retry the same provider
                    # instead.
                    # The caller's routing is sent as given: back off and retry
                    # it rather than add an ignore list of our own.
                    known = set(name_to_slug.values()) or set(routing.get("order", []))
                    would_exclude = set(excluded_slugs) | {err.provider_slug}
                    if caller_routing is not None or (known and would_exclude >= known):
                        backoff = 2 * attempt
                        reason = "caller routing" if caller_routing is not None else "no alternative providers"
                        print(f"  429 from {err.provider_slug} ({reason}), backing off {backoff}s (attempt {attempt}/{MAX_PROVIDER_RETRIES})")
                        await asyncio.sleep(backoff)
                        continue
                    print(f"  429 from {err.provider_slug}, retrying without it (attempt {attempt}/{MAX_PROVIDER_RETRIES})")
                    excluded_slugs.append(err.provider_slug)
                    continue
                await resp.aclose()
                raise err
            break  # success

        generation_id = resp.headers.get("x-generation-id")
        print(f"Stream opened gen={generation_id or 'unknown'} model={model}")

        state = _create_initial_state()
        if generation_id:
            state["generation_id"] = generation_id
        chunks_received = 0
        last_data_time = time.monotonic()

        try:
            async for line in resp.aiter_lines():
                now = time.monotonic()

                # SSE keep-alive comment — reset timer but don't process
                if line.startswith(":"):
                    last_data_time = now
                    continue

                if not line.startswith("data: "):
                    continue

                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    nfr = state.get("native_finish_reason")
                    nfr_str = f" native_finish={nfr}" if nfr else ""
                    cached = state.get("cached_tokens")
                    cached_str = f" cached_tokens={cached}" if cached else ""
                    print(
                        f"Stream done gen={generation_id} chunks={chunks_received}"
                        f" provider={state.get('provider', '?')}"
                        f" model={state.get('actual_model', '?')}"
                        f" in={state.get('input_tokens', 0)} out={state.get('output_tokens', 0)}"
                        f" reasoning={state.get('reasoning_tokens', 0)}"
                        f" cost_usd={state.get('cost_usd', 'n/a')}"
                        f"{cached_str}{nfr_str}"
                    )
                    break

                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    print(f"  Bad SSE JSON: {data_str[:200]}")
                    continue

                last_data_time = now
                chunks_received += 1

                finish_reason, chunk_delta = _parse_sse_chunk(data, state)
                output = _build_output(state)
                yield (output, chunk_delta) if with_deltas else output

        except httpx.ReadTimeout:
            detail = f"no data for {STREAM_SILENCE_TIMEOUT}s after {chunks_received} chunks"
            if generation_id:
                detail += f" [gen:{generation_id}]"
            raise RuntimeError(f"Stream timed out — {detail}")
        finally:
            await resp.aclose()


# ---------------------------------------------------------------------------
# App base
# ---------------------------------------------------------------------------
# Every app in this namespace subclasses these. inference.py keeps only the
# model-specific config and a typed run() (function discovery and the openai
# adapter read AppInput/AppOutput from run's hints).

class OpenRouterInput(LLMInput):
    # Declared here until the apps' inferencesh declares it on LLMInput:
    # an undeclared key is dropped on validation.
    cache_key: Optional[str] = Field(
        default=None,
        description=(
            "Stable id of the conversation, the same on each of its calls. Sent to OpenRouter as "
            "session_id and prompt_cache_key, so the conversation's calls share one provider route and prompt cache."
        ),
    )


class OpenRouterOutput(LLMOutput):
    images: Optional[List[File]] = None


class OpenRouterChatApp(OpenAIChatMixin, BaseApp):
    async def setup(self):
        if not os.getenv("OPENROUTER_API_KEY"):
            raise ValueError("OPENROUTER_API_KEY environment variable is required")
        print("OpenRouter ready")

    async def _stream(
        self, input_data, output_type: Type[OpenRouterOutput], model: str,
        sampling_defaults: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[Union[LLMDelta, OpenRouterOutput], None]:
        last_output = None
        async for output, delta in stream_completion(
            os.environ["OPENROUTER_API_KEY"], input_data, model, with_deltas=True, sampling_defaults=sampling_defaults,
        ):
            if delta:
                yield LLMDelta(**delta)
            last_output = output
        if last_output:
            yield output_type(**last_output)
