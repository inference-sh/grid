from typing import AsyncGenerator, Union
from pydantic import Field

from inferencesh import BaseApp
from inferencesh.models.llm import LLMInput, LLMOutput, LLMDelta
from inferencesh.openai import OpenAIChatMixin
from .melious import stream_completion

DEFAULT_MODEL = "deepseek-v4.1-flash-1017"
VISION = True
REPLAYS_REASONING = True
MAX_OUTPUT_TOKENS = 393216  # DeepSeek V4.1 Flash maximum output


class AppInput(LLMInput):
    """DeepSeek V4.1 Flash 1017 via the Melious Chat Completions API: text and image input, tools, reasoning."""
    context_size: int = Field(default=1000000, description="The context size for the model.")


class AppOutput(LLMOutput):
    """Response text, reasoning, tool calls and token usage."""
    pass


class App(OpenAIChatMixin, BaseApp):

    async def setup(self, metadata):
        print(f"Melious ready model={DEFAULT_MODEL}")

    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        last_output = None

        async for output, delta in stream_completion(input_data, DEFAULT_MODEL, vision=VISION, replays_reasoning=REPLAYS_REASONING, max_output_tokens=MAX_OUTPUT_TOKENS, with_deltas=True):
            if delta:
                yield LLMDelta(**delta)
            last_output = output

        if last_output:
            yield AppOutput(**last_output)

    async def unload(self):
        pass
