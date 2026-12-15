import os
from typing import AsyncGenerator, Literal, Union
from pydantic import Field, field_validator

from inferencesh import BaseApp
from inferencesh.models.llm import LLMInput, LLMOutput, LLMDelta
from inferencesh.openai import OpenAIChatMixin
from .openai_llm import stream_completion

OPENAI_KEY = os.getenv("OPENAI_KEY")
MODEL = "chat-latest"
MAX_OUTPUT_TOKENS = 128000
# chat-latest accepts only reasoning effort "medium" (cloud run 6ber7vr3: "'none' is not
# supported with the 'chat-latest' model. Supported values are: 'medium'."), so the
# schema offers that one value and any other value (e.g. from the OpenAI-compatible
# entry point) is sent as "medium".
SUPPORTS_NONE_REASONING = False
REASONING_EFFORT = "medium"


class AppInput(LLMInput):
    """chat-latest (ChatGPT Instant) via the OpenAI Responses API: text, image and file input, tools."""
    context_size: int = Field(default=400000, description="The context size for the model.")
    reasoning_effort: Literal["medium"] = Field(
        default=REASONING_EFFORT,
        description="Fixed: chat-latest only accepts reasoning effort 'medium'.",
    )

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _only_medium(cls, v):
        return REASONING_EFFORT


class AppOutput(LLMOutput):
    """Response text, reasoning summary, tool calls and token usage."""
    pass


class App(OpenAIChatMixin, BaseApp):

    async def setup(self):
        if not OPENAI_KEY:
            raise ValueError("OPENAI_KEY environment variable is required")
        print(f"OpenAI ready model={MODEL}")

    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        last_output = None

        async for output, delta in stream_completion(
            OPENAI_KEY,
            input_data,
            MODEL,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            supports_none_reasoning=SUPPORTS_NONE_REASONING,
            with_deltas=True,
        ):
            if delta:
                yield LLMDelta(**delta)
            last_output = output

        if last_output:
            yield AppOutput(**last_output)

    async def unload(self):
        pass
