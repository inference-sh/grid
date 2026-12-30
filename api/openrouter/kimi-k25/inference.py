from typing import AsyncGenerator, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta
from .openrouter import OpenRouterChatApp, OpenRouterInput, OpenRouterOutput

DEFAULT_MODEL = "moonshotai/kimi-k2.5"
# Moonshot recommended (https://huggingface.co/moonshotai/Kimi-K2.5): temperature
# 1.0 in thinking mode, 0.6 in instant mode; top_p 0.95.
THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95}
INSTANT_SAMPLING = {"temperature": 0.6, "top_p": 0.95}


def sampling_defaults(input_data) -> dict:
    return INSTANT_SAMPLING if input_data.reasoning_effort == "none" else THINKING_SAMPLING


class AppInput(OpenRouterInput):
    """OpenRouter input model with reasoning and tools support."""
    reasoning_exclude: bool = Field(default=False, description="Exclude reasoning tokens from response")
    context_size: int = Field(default=200000, description="The context size for the model.")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: Moonshot's recommendation, 1.0 thinking and 0.6 instant.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL, sampling_defaults=sampling_defaults(input_data)):
            yield out
