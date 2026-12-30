from typing import AsyncGenerator, Optional, Union
from pydantic import Field

from inferencesh.models.llm import LLMDelta
from .openrouter import OpenRouterChatApp, OpenRouterInput, OpenRouterOutput, ProviderRouting


class AppInput(OpenRouterInput):
    """OpenRouter input model with reasoning and tools support."""
    model: str = Field(default="openai/gpt-6-luna", description="The OpenRouter model id to use for the inference, e.g. openai/gpt-6-luna or anthropic/claude-sonnet-5.5.")
    context_size: int = Field(
        default=128000,
        description=(
            "Context window, in tokens, that agents compact the conversation against; the app does not truncate. "
            "Default 128000: at or below the window of nearly every tool-capable OpenRouter model "
            "(the default model has about 1M). Set it to the chosen model's context_length "
            "(https://openrouter.ai/api/v1/models) to use more of a larger window, or lower for a model with a smaller one."
        ),
    )
    provider: Optional[ProviderRouting] = Field(
        default=None,
        description=(
            "OpenRouter provider routing (https://openrouter.ai/docs/features/provider-routing), sent as given. "
            "Pin a provider with {\"only\": [\"deepinfra\"]}, or {\"order\": [\"deepinfra\"], \"allow_fallbacks\": false}. "
            "An empty object {} leaves routing to OpenRouter, which keeps a conversation on the provider whose prompt cache is warm (sticky routing). "
            "Omitted: the app orders providers by live uptime with fallbacks allowed, which turns OpenRouter's sticky routing off."
        ),
    )


class AppOutput(OpenRouterOutput):
    """OpenRouter output model with reasoning, tool calls, and usage information."""


class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        async for out in self._stream(input_data, AppOutput, input_data.model):
            yield out
