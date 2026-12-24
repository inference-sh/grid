"""No-network tests for minimax_llm: delta extraction and param policy."""

import importlib.util
import sys
from pathlib import Path

import pytest

from inferencesh.llm_types_gen import ResponseFormat, ResponseFormatType, ToolChoice, ToolChoiceMode
from inferencesh.models.llm import LLMInput

_spec = importlib.util.spec_from_file_location("minimax_llm", Path(__file__).with_name("minimax_llm.py"))
minimax_llm = importlib.util.module_from_spec(_spec)
sys.modules["minimax_llm"] = minimax_llm
_spec.loader.exec_module(minimax_llm)

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def body(**kw):
    return minimax_llm._build_request_body(LLMInput(text="hi", **kw), "MiniMax-M3")


class TestParams:
    def test_tools_default_auto(self):
        b = body(tools=TOOLS)
        assert b["tool_choice"] == "auto" and b["tools"]

    def test_tool_choice_none_drops_tools(self):
        b = body(tools=TOOLS, tool_choice=ToolChoice(mode=ToolChoiceMode.NONE))
        assert "tools" not in b and "tool_choice" not in b

    @pytest.mark.parametrize("choice", [
        ToolChoice(mode=ToolChoiceMode.REQUIRED),
        ToolChoice(mode=ToolChoiceMode.FUNCTION, name="f"),
    ])
    def test_undocumented_tool_choice_rejected(self, choice):
        with pytest.raises(ValueError, match="tool_choice"):
            body(tools=TOOLS, tool_choice=choice)

    def test_text_response_format_ok_json_rejected(self):
        assert "response_format" not in body(response_format=ResponseFormat(type=ResponseFormatType.TEXT))
        with pytest.raises(ValueError, match="response_format"):
            body(response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT))


class TestDeltaExtraction:
    def test_content_reasoning_and_tool_call_deltas(self):
        state = minimax_llm._create_initial_state()
        fr, d = minimax_llm._parse_sse_chunk({"choices": [{"delta": {"content": "Hel", "reasoning_content": "why"}}]}, state)
        assert fr is None and d == {"response": "Hel", "reasoning": "why"}
        tc = [{"index": 0, "id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a"'}}]
        _, d = minimax_llm._parse_sse_chunk({"choices": [{"delta": {"tool_calls": tc}}]}, state)
        assert d == {"tool_calls": tc}
        _, d = minimax_llm._parse_sse_chunk({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ':1}'}}]}, "finish_reason": "tool_calls"}]}, state)
        assert state["tool_calls"][0]["function"]["arguments"] == '{"a":1}'
        assert minimax_llm._build_output(state)["response"] == "Hel"

    def test_usage_only_chunk_yields_no_delta(self):
        state = minimax_llm._create_initial_state()
        fr, d = minimax_llm._parse_sse_chunk({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}, state)
        assert (fr, d) == (None, None) and state["input_tokens"] == 3


# ── inline <think> handling ───────────────────────────────────────────

from minimax_llm import _create_initial_state, _parse_sse_chunk, _split_think


def _chunk(content=None, reasoning_content=None):
    d = {}
    if content is not None: d["content"] = content
    if reasoning_content is not None: d["reasoning_content"] = reasoning_content
    return {"choices": [{"delta": d, "finish_reason": None}]}


class TestSplitThink:
    def test_block_removed_and_extracted(self):
        assert _split_think("<think>plan</think>answer") == ("answer", "plan")
        assert _split_think("<think>plan</think>\n\nanswer") == ("answer", "plan")

    def test_unterminated_block_is_thinking(self):
        assert _split_think("<think>still going") == ("", "still going")

    def test_partial_trailing_tag_held_back(self):
        assert _split_think("hello <thi") == ("hello ", "")
        assert _split_think("hello </thi") == ("hello ", "")
        assert _split_think("hello <") == ("hello ", "")

    def test_plain_text_untouched(self):
        assert _split_think("just text") == ("just text", "")


class TestThinkDeltas:
    def test_inline_think_split_across_chunks_without_reasoning_field(self):
        st = _create_initial_state(); deltas = []
        for piece in ["<thi", "nk>pla", "n</think>ans", "wer"]:
            _, d = _parse_sse_chunk(_chunk(content=piece), st)
            deltas.append(d)
        assert st["response"] == "answer" and st["reasoning"] == "plan"
        assert "".join(d.get("response", "") for d in deltas if d) == "answer"
        assert "".join(d.get("reasoning", "") for d in deltas if d) == "plan"
        assert all("<" not in d.get("response", "") for d in deltas if d)

    def test_reasoning_field_wins_over_inline_block(self):
        st = _create_initial_state()
        _, d1 = _parse_sse_chunk(_chunk(content="<think>dup", reasoning_content="real"), st)
        _, d2 = _parse_sse_chunk(_chunk(content="</think>ok"), st)
        assert st["reasoning"] == "real"          # not "real" + "dup"
        assert st["response"] == "ok"
        assert d1 == {"reasoning": "real"}
        assert d2 == {"response": "ok"}


class TestReasoningState:
    CALL = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}

    def test_reasoning_split_requested(self):
        assert body()["reasoning_split"] is True

    def test_streamed_details_land_in_reasoning_state(self):
        state = minimax_llm._create_initial_state()
        for text in ("The user wants", " the weather."):
            minimax_llm._parse_sse_chunk({"choices": [{"delta": {"reasoning_content": text, "reasoning_details": [
                {"type": "reasoning.text", "id": "reasoning-text-1", "format": "MiniMax-response-v1", "index": 0, "text": text}]}}]}, state)
        out = minimax_llm._build_output(state)
        assert out["reasoning"] == "The user wants the weather."
        assert out["reasoning_state"] == {"minimax": [{"type": "reasoning.text", "id": "reasoning-text-1",
                                                       "format": "MiniMax-response-v1", "index": 0, "text": "The user wants the weather."}]}
        assert "reasoning_details" not in out

    def test_own_entry_replayed_foreign_left_out(self):
        from inferencesh.models.llm import ContextMessage, ContextMessageRole
        mine = [{"type": "reasoning.text", "id": "reasoning-text-1", "format": "MiniMax-response-v1", "index": 0, "text": "t"}]
        b = minimax_llm._build_request_body(LLMInput(role=ContextMessageRole.TOOL, tool_call_id="call_1", text="{}", context=[
            ContextMessage(role=ContextMessageRole.USER, text="hi"),
            ContextMessage(role=ContextMessageRole.ASSISTANT, text="", tool_calls=[self.CALL],
                           reasoning_state={"minimax": mine, "openrouter": [{"type": "reasoning.text", "text": "x"}]}),
        ]), "MiniMax-M3")
        assistant = next(m for m in b["messages"] if m["role"] == "assistant")
        assert assistant["reasoning_details"] == mine


class TestSamplingAndLength:
    def test_unset_is_not_sent(self):
        b = body()
        for name in ("temperature", "top_p", "top_k", "max_tokens"):
            assert name not in b

    def test_set_is_sent(self):
        b = body(temperature=0.5, top_k=-1)
        assert b["temperature"] == 0.5 and "top_k" not in b

    def test_declared_model_max(self):
        b = minimax_llm._build_request_body(LLMInput(text="hi"), "MiniMax-M3", max_output_tokens=512000)
        assert b["max_tokens"] == 512000
        b = minimax_llm._build_request_body(LLMInput(text="hi", max_tokens=9000), "MiniMax-M3", max_output_tokens=512000)
        assert b["max_tokens"] == 9000
