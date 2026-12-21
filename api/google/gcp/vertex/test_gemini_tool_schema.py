"""No-network tests: $schema/$id stripping and the json+tools submit rule."""
import importlib
import sys
import types as _t
from pathlib import Path

import jsonschema

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import gemini_chat_helper as h  # noqa: E402

pkg = _t.ModuleType("neon")
pkg.__path__ = [str(HERE / "gemini-4-neon")]
sys.modules["neon"] = pkg
neon = importlib.import_module("neon.inference")

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather",
        "parameters": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "$id": "root",
            "type": "object",
            "properties": {
                "$id": {"type": "string"},
                "loc": {"$schema": "x", "type": "object", "properties": {"city": {"$id": "c", "type": "string"}}},
                "tags": {"type": "array", "items": {"$schema": "x", "type": "string"}},
            },
            "required": ["loc"],
        },
    },
}


def test_strip_nested_and_keeps_property_named_id():
    tools = h.convert_tools_to_gemini([TOOL])
    p = tools[0].function_declarations[0].parameters
    dumped = p.model_dump(exclude_none=True) if hasattr(p, "model_dump") else p
    s = str(dumped)
    assert "$schema" not in s and "json-schema.org" not in s
    assert "$id" in dumped["properties"]  # property name kept
    assert "city" in dumped["properties"]["loc"]["properties"]


def _schema(model):
    return model.model_json_schema()


def test_openai_schema_refuses_json_with_tools():
    sch = _schema(neon.OpenAIInput)
    bad = {"messages": [{"role": "user", "content": "hi"}], "tools": [TOOL], "response_format": {"type": "json_object"}}
    ok1 = {"messages": [{"role": "user", "content": "hi"}], "tools": [TOOL]}
    ok2 = {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}}
    ok3 = {"messages": [{"role": "user", "content": "hi"}], "tools": [TOOL], "response_format": {"type": "text"}}
    v = jsonschema.Draft202012Validator(sch)
    assert not v.is_valid(bad)
    for ok in (ok1, ok2, ok3):
        assert v.is_valid(ok), list(v.iter_errors(ok))


def test_run_schema_refuses_json_with_tools():
    v = jsonschema.Draft202012Validator(_schema(neon.AppInput))
    assert not v.is_valid({"text": "hi", "tools": [TOOL], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}})
    assert v.is_valid({"text": "hi", "tools": [TOOL]})
    assert v.is_valid({"text": "hi", "tools": [], "response_format": {"type": "json_object"}})
