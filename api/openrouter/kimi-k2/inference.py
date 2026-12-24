from typing import AsyncGenerator, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta, LLMInput
from .openrouter import OpenRouterChatApp, OpenRouterOutput

# Kimi K2 Instruct (0905), the non-thinking K2; openrouter/kimi-k2-thinking serves the thinking model.
DEFAULT_MODEL = "moonshotai/kimi-k2-0905"
# Moonshot recommended (https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905).
SAMPLING_DEFAULTS = {"temperature": 0.6}


class AppInput(LLMInput):
    """OpenRouter input model with reasoning and tools support."""
    reasoning_exclude: bool = Field(default=False, description="Exclude reasoning tokens from response")
    context_size: int = Field(default=262144, description="The context size for the model.")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: 0.6, Moonshot's recommendation.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL, sampling_defaults=SAMPLING_DEFAULTS):
            yield out
