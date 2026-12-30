from typing import AsyncGenerator, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta
from .openrouter import OpenRouterChatApp, OpenRouterInput, OpenRouterOutput

DEFAULT_MODEL = "deepseek/deepseek-v3.2"


class AppInput(OpenRouterInput):
    """OpenRouter input model with reasoning and tools support."""
    reasoning_exclude: bool = Field(default=False, description="Exclude reasoning tokens from response")
    context_size: int = Field(default=200000, description="The context size for the model.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL):
            yield out
