from typing import AsyncGenerator, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta
from .openrouter import OpenRouterChatApp, OpenRouterInput, OpenRouterOutput

DEFAULT_MODEL = "qwen/qwen3-32b"
# Qwen3 model-card recommended sampling (https://huggingface.co/Qwen/Qwen3-32B).
THINKING_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
NON_THINKING_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


def sampling_defaults(input_data) -> dict:
    return NON_THINKING_SAMPLING if input_data.reasoning_effort == "none" else THINKING_SAMPLING


class AppInput(OpenRouterInput):
    """OpenRouter input model with reasoning and tools support."""
    reasoning_exclude: bool = Field(default=False, description="Exclude reasoning tokens from response")
    context_size: int = Field(default=131072, description="The context size for the model.")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: the Qwen3 model card's, 0.6 thinking and 0.7 non-thinking.")
    top_k: Optional[int] = Field(default=None, ge=-1, description="Top-k sampling. -1 to disable. Unset: 20, the Qwen3 model card's.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL, sampling_defaults=sampling_defaults(input_data)):
            yield out
