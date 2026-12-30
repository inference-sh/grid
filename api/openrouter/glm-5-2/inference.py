from typing import AsyncGenerator, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta
from .openrouter import OpenRouterChatApp, OpenRouterInput, OpenRouterOutput

DEFAULT_MODEL = "z-ai/glm-5.2"


class AppInput(OpenRouterInput):
    """OpenRouter input model for GLM 5.2."""
    context_size: int = Field(default=1048576, description="The context size for the model.")
    # Unset sampling is Z.ai's model default, which OpenRouter applies (temperature 1, top_p 0.95).
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: the model's default.")


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with tool calls and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL):
            yield out
