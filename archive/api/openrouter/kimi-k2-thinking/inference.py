from typing import AsyncGenerator, Literal, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta, LLMInput
from .openrouter import OpenRouterChatApp, OpenRouterOutput

DEFAULT_MODEL = "moonshotai/kimi-k2-thinking"
# Moonshot recommended (https://huggingface.co/moonshotai/Kimi-K2-Thinking).
SAMPLING_DEFAULTS = {"temperature": 1.0}


class AppInput(LLMInput):
    """OpenRouter input model with reasoning and tools support."""
    # Reasoning is mandatory on this endpoint: OpenRouter refuses effort "none".
    reasoning_effort: Literal["low", "medium", "high"] = Field(default="low", description="Reasoning effort. This model always reasons; it cannot be turned off.")
    reasoning_exclude: bool = Field(default=False, description="Exclude reasoning tokens from response")
    context_size: int = Field(default=200000, description="The context size for the model.")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: 1.0, Moonshot's recommendation.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL, sampling_defaults=SAMPLING_DEFAULTS):
            yield out
