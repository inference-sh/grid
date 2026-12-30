"""Tests for openrouter.py usage reporting."""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("openrouter", Path(__file__).with_name("openrouter.py"))
openrouter = importlib.util.module_from_spec(_spec)
sys.modules["openrouter"] = openrouter
_spec.loader.exec_module(openrouter)


class TestUsage:
    def test_cache_reads_and_writes_reach_usage_and_token_report(self):
        state = openrouter._create_initial_state()
        openrouter._parse_sse_chunk({"id": "gen-1", "choices": [], "usage": {
            "prompt_tokens": 1000, "completion_tokens": 20, "cost": 0.0123,
            "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 300},
            "completion_tokens_details": {"reasoning_tokens": 5}}}, state)
        out = openrouter._build_output(state)
        u = out["usage"]
        assert (u.prompt_tokens, u.cached_tokens, u.cache_write_tokens, u.completion_tokens, u.reasoning_tokens) == (1000, 600, 300, 20, 5)
        text, raw = out["output_meta"].inputs
        # The text item comes first: formulas read inputs[0] as the prompt.
        assert (text.type, text.tokens, text.cached_tokens, text.cache_write_tokens) == ("text", 1000, 600, 300)
        assert raw.type == "raw" and raw.cost == 1.23
        assert out["output_meta"].outputs[0].tokens == 20

    def test_no_usage_reports_no_tokens(self):
        out = openrouter._build_output(openrouter._create_initial_state())
        assert "usage" not in out and "output_meta" not in out


CALL = {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


def _chunk(details):
    return {"choices": [{"delta": {"reasoning_details": details}}]}


class TestReasoningState:
    # The fragments OpenRouter streamed for anthropic/claude-haiku-4.5 with a
    # tool call (the signature comes on a fragment of its own).
    STREAMED = [
        {"type": "reasoning.text", "text": "The user wants", "format": "anthropic-claude-v1", "index": 0},
        {"type": "reasoning.text", "text": " the weather.", "format": "anthropic-claude-v1", "index": 0},
        {"type": "reasoning.text", "signature": "c2ln", "format": "anthropic-claude-v1", "index": 0},
    ]
    BLOCK = [{"type": "reasoning.text", "text": "The user wants the weather.", "signature": "c2ln",
              "format": "anthropic-claude-v1", "index": 0}]

    def test_streamed_details_land_in_reasoning_state_as_whole_blocks(self):
        state = openrouter._create_initial_state()
        for d in self.STREAMED:
            openrouter._parse_sse_chunk(_chunk([d]), state)
        out = openrouter._build_output(state)
        assert out["reasoning_state"] == {"openrouter": self.BLOCK}
        assert "reasoning_details" not in out
        assert openrouter.OpenRouterOutput(**out).reasoning_state == {"openrouter": self.BLOCK}

    def test_no_details_no_state(self):
        assert "reasoning_state" not in openrouter._build_output(openrouter._create_initial_state())

    def test_own_entry_replayed_foreign_left_out(self):
        from inferencesh.models.llm import ContextMessage, ContextMessageRole, LLMInput
        inp = LLMInput(role=ContextMessageRole.TOOL, tool_call_id="toolu_1", text='{"temp_c": 17}', context=[
            ContextMessage(role=ContextMessageRole.USER, text="weather?"),
            ContextMessage(role=ContextMessageRole.ASSISTANT, text="", tool_calls=[CALL],
                           reasoning_state={"openrouter": self.BLOCK, "minimax": [{"type": "reasoning.text", "text": "x"}]}),
            ContextMessage(role=ContextMessageRole.USER, text="and now?"),
            ContextMessage(role=ContextMessageRole.ASSISTANT, text="ok", reasoning_state={"gemini": {"signatures": ["eA=="]}}),
        ])
        assistants = [m for m in openrouter._build_request_body(inp, "anthropic/claude-haiku-4.5")["messages"] if m["role"] == "assistant"]
        assert assistants[0]["reasoning_details"] == self.BLOCK
        assert "reasoning_details" not in assistants[1]


def _input(**kw):
    from inferencesh.models.llm import LLMInput

    class Input(LLMInput):
        provider: openrouter.Optional[openrouter.ProviderRouting] = None

    return Input(text="hi", **kw)


HEALTH = {"order": ["deepinfra", "together"], "_name_to_slug": {"DeepInfra": "deepinfra"}}


class TestProviderRouting:
    def test_no_provider_keeps_health_order_with_fallbacks(self):
        body = openrouter._build_request_body(_input(), "deepseek/deepseek-v4.1-flash", provider_routing=HEALTH)
        assert body["provider"] == {"allow_fallbacks": True, "order": ["deepinfra", "together"]}

    def test_caller_provider_sent_as_given_without_health_order(self):
        inp = _input(provider={"only": ["deepinfra"], "allow_fallbacks": False, "max_price": {"prompt": 1}})
        body = openrouter._build_request_body(inp, "deepseek/deepseek-v4.1-flash", provider_routing=HEALTH)
        assert body["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False, "max_price": {"prompt": 1}}

    def test_empty_provider_leaves_routing_to_openrouter(self):
        body = openrouter._build_request_body(_input(provider={}), "deepseek/deepseek-v4.1-flash", provider_routing=HEALTH)
        assert "provider" not in body

    def test_any_model_schema(self):
        import importlib
        import types
        pkg = types.ModuleType("open_router")
        pkg.__path__ = [str(Path(__file__).with_name("open-router"))]
        sys.modules["open_router"] = pkg
        sys.modules["open_router.openrouter"] = openrouter
        app = importlib.import_module("open_router.inference")
        props = app.AppInput.model_json_schema()["properties"]
        assert props["context_size"]["default"] == 128000
        assert props["provider"]["default"] is None
        assert app.AppInput(text="hi").provider is None


class TestCacheKey:
    MODEL = "deepseek/deepseek-v4.1-flash"

    def test_cache_key_sent_as_session_id_and_prompt_cache_key(self):
        inp = openrouter.OpenRouterInput(text="hi", cache_key="01JH7Q3Z5W8XKX9V2M4N6P8R0T")
        body = openrouter._build_request_body(inp, self.MODEL, provider_routing=HEALTH)
        assert body["session_id"] == "01JH7Q3Z5W8XKX9V2M4N6P8R0T"
        assert body["prompt_cache_key"] == "01JH7Q3Z5W8XKX9V2M4N6P8R0T"

    def test_no_cache_key_sends_neither(self):
        body = openrouter._build_request_body(openrouter.OpenRouterInput(text="hi"), self.MODEL, provider_routing=HEALTH)
        assert "session_id" not in body and "prompt_cache_key" not in body

    def test_input_without_the_field_sends_neither(self):
        # An LLMInput from an SDK that predates cache_key.
        body = openrouter._build_request_body(_input(), self.MODEL, provider_routing=HEALTH)
        assert "session_id" not in body and "prompt_cache_key" not in body

    def test_key_over_openrouter_limit_not_sent(self):
        inp = openrouter.OpenRouterInput(text="hi", cache_key="k" * (openrouter.SESSION_ID_MAX_LEN + 1))
        body = openrouter._build_request_body(inp, self.MODEL, provider_routing=HEALTH)
        assert "session_id" not in body and "prompt_cache_key" not in body

    def test_every_app_input_keeps_cache_key(self):
        import importlib
        import types
        root = Path(__file__).parent
        for d in sorted(p for p in root.iterdir() if (p / "inference.py").exists()):
            name = "or_app_" + d.name.replace("-", "_")
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(d)]
            sys.modules[name] = pkg
            sys.modules[name + ".openrouter"] = openrouter
            app = importlib.import_module(name + ".inference")
            assert app.AppInput.model_validate({"text": "hi", "cache_key": "chat-1"}).cache_key == "chat-1", d.name
            assert "cache_key" in app.AppInput.model_json_schema()["properties"], d.name


class TestContextLength:
    def test_health_records_largest_endpoint_window(self, monkeypatch):
        import asyncio
        import httpx

        def handler(request):
            return httpx.Response(200, json={"data": {"endpoints": [
                {"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "status": 0, "uptime_last_5m": 100, "context_length": 1048576},
                {"provider_name": "Alibaba", "tag": "alibaba", "status": 0, "uptime_last_5m": 100, "context_length": 1000000},
            ]}})

        real = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        cfg = asyncio.run(openrouter._fetch_provider_health("deepseek/deepseek-v4.1-flash"))
        assert cfg["_context_length"] == 1048576
        assert cfg["order"] == ["deepinfra", "alibaba"]

    def test_caller_routing_429_retries_as_given(self, monkeypatch):
        import asyncio
        import json as _json
        import httpx

        sent = []

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": {"endpoints": [
                    {"provider_name": "DeepInfra", "tag": "deepinfra", "status": 0, "uptime_last_5m": 100, "context_length": 1048576},
                    {"provider_name": "Together", "tag": "together", "status": 0, "uptime_last_5m": 100, "context_length": 1048576},
                ]}})
            sent.append(_json.loads(request.content)["provider"])
            if len(sent) == 1:
                return httpx.Response(429, json={"error": {"code": 429, "message": "busy", "metadata": {"provider_name": "DeepInfra"}}})
            return httpx.Response(200, text='data: {"provider": "DeepInfra", "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')

        real = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        real_sleep = asyncio.sleep
        monkeypatch.setattr(openrouter.asyncio, "sleep", lambda s: real_sleep(0))
        openrouter._health_cache.clear()

        async def go():
            return [o async for o in openrouter.stream_completion("k", _input(provider={"only": ["deepinfra"]}), "m/x")]

        outs = asyncio.run(go())
        assert sent == [{"only": ["deepinfra"]}, {"only": ["deepinfra"]}]
        assert outs[-1]["response"] == "ok"


def _app(app_dir):
    """An app's inference module, with its openrouter.py the one under test."""
    import importlib
    import types
    name = app_dir.replace("-", "_")
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(Path(__file__).with_name(app_dir))]
    sys.modules[name] = pkg
    sys.modules[f"{name}.openrouter"] = openrouter
    return importlib.import_module(f"{name}.inference")


class TestSamplingAndLength:
    """Only what the caller set, plus the app's declared model defaults;
    OpenRouter applies the model author's defaults to the rest."""

    @staticmethod
    def _body(sampling_defaults=None, **kw):
        return openrouter._build_request_body(_input(**kw), "qwen/qwen3-32b", provider_routing=HEALTH, sampling_defaults=sampling_defaults)

    def test_unset_is_not_sent(self):
        body = self._body()
        for name in ("temperature", "top_p", "top_k", "min_p", "max_tokens"):
            assert name not in body

    def test_set_is_sent(self):
        body = self._body(temperature=0.3, max_tokens=2048, stop=["END"])
        assert body["temperature"] == 0.3 and body["max_tokens"] == 2048
        assert "END" in body["stop"] and "<|im_end|>" in body["stop"]

    def test_declared_default_is_sent_and_the_caller_wins(self):
        body = self._body({"temperature": 0.6, "top_k": 20}, temperature=0.1)
        assert body["temperature"] == 0.1 and body["top_k"] == 20

    def test_qwen_modes(self):
        app = _app("qwen3-32b")
        thinking = self._body(app.sampling_defaults(app.AppInput(text="hi", reasoning_effort="low")), reasoning_effort="low")
        assert (thinking["temperature"], thinking["top_p"], thinking["top_k"]) == (0.6, 0.95, 20)
        plain = app.AppInput(text="hi")
        body = openrouter._build_request_body(plain, "qwen/qwen3-32b", provider_routing=HEALTH, sampling_defaults=app.sampling_defaults(plain))
        assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.8, 20)
        assert "/no_think" in body["messages"][-1]["content"]

    def test_schema_declares_no_sampling_defaults(self):
        for app_dir in ("qwen3-32b", "kimi-k2", "kimi-k25", "kimi-k26", "kimi-k2-thinking", "glm-5-2",
                        "gemini-3-flash-preview", "gemini-3-1-pro-preview", "open-router"):
            props = _app(app_dir).AppInput.model_json_schema()["properties"]
            for name in ("temperature", "top_p", "top_k", "min_p", "max_tokens"):
                assert props[name].get("default") is None, (app_dir, name)
