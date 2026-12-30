from typing import AsyncGenerator, Literal, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta
from .openrouter import OpenRouterChatApp, OpenRouterInput, OpenRouterOutput

DEFAULT_MODEL = "google/gemini-3.1-pro-preview"


class AppInput(OpenRouterInput):
    """OpenRouter input model with reasoning and tools support."""
    # Reasoning is mandatory on this endpoint: OpenRouter refuses effort "none".
    reasoning_effort: Literal["low", "medium", "high"] = Field(default="low", description="Reasoning effort. This model always reasons; it cannot be turned off.")
    reasoning_exclude: bool = Field(default=False, description="Exclude reasoning tokens from response")
    context_size: int = Field(default=1048576, description="The context size for the model.")
    # Unset sampling is Google's model default (OpenRouter takes no top_k for this model).
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: the model's default.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL):
            yield out
