import os
from typing import AsyncGenerator, List, Optional, Union
from pydantic import ConfigDict, Field

from inferencesh import BaseApp, BaseAppOutput
from inferencesh.models.llm import (
    LLMInput,
    LLMOutput,
    LLMDelta,
)
from inferencesh.openai import OpenAIChatMixin
from inferencesh.openai.types import ChatCompletion, ChatCompletionChunk, ChatCompletionInput
from .gemini_chat_helper import create_vertex_client, setup_logger, stream_completion

DEFAULT_MODEL = "gemini-4-hydrogen"

# Gemini does not combine structured (JSON) output with function calling.
# Declared in the input schema so the API refuses the pair at submit time
# (a client error) instead of the app failing the task (a 500).
JSON_WITH_TOOLS_REFUSED = {
    "not": {
        "required": ["tools", "response_format"],
        "properties": {
            "tools": {"type": "array", "minItems": 1},
            "response_format": {
                "type": "object",
                "required": ["type"],
                "properties": {"type": {"enum": ["json_object", "json_schema"]}},
            },
        },
    },
    "description": "response_format json_object/json_schema cannot be combined with tools on Gemini.",
}


class AppInput(LLMInput):
    model_config = ConfigDict(json_schema_extra=JSON_WITH_TOOLS_REFUSED)

    context_size: int = Field(default=1048576, description="The context size for the model.")
    # Unset sampling is the model's default, which Vertex applies.
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: the model's default.")
    top_k: Optional[int] = Field(default=None, ge=-1, description="Top-k sampling. -1 to disable. Unset: the model's default.")


class OpenAIInput(ChatCompletionInput):
    model_config = ConfigDict(json_schema_extra=JSON_WITH_TOOLS_REFUSED)


class AppOutput(LLMOutput, BaseAppOutput):
    pass


class App(OpenAIChatMixin, BaseApp):

    async def setup(self):
        self.logger = setup_logger(__name__)
        self.client = create_vertex_client()
        self.logger.info("Gemini 4 Hydrogen (Vertex AI) ready")

    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        last_output = None
        # Gemini 4 takes thinking_level (low/medium/high), not a token budget,
        # and cannot turn thinking off: reasoning_effort=none is the model default.
        async for output, delta in stream_completion(
            self.client, input_data, DEFAULT_MODEL, thinking_levels=True, with_deltas=True,
        ):
            if delta:
                yield LLMDelta(**delta)
            last_output = output
        if last_output:
            yield AppOutput(**last_output)

    async def openai(self, input_data: OpenAIInput) -> AsyncGenerator[Union[ChatCompletionChunk, ChatCompletion], None]:
        """OpenAI Chat Completions compatible entry point."""
        async for chunk in super().openai(input_data):
            yield chunk

    async def unload(self):
        pass
