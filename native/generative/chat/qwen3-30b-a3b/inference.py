import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from inferencesh import BaseApp
from inferencesh.openai import OpenAIChatMixin
from inferencesh.llm_types_gen import ToolChoiceMode
from inferencesh.models.llm import (
    LLMInput,
    LLMOutput,
    LLMDelta,
    build_messages,
    stream_generate,
    sampling_params,
    ResponseTransformer,
)
from typing import AsyncGenerator, Union
from pydantic import Field

from llama_cpp import Llama

import os.path

MODEL_REPO = "lmstudio-community/Qwen3-30B-A3B-GGUF"
MODEL_FILENAME = "Qwen3-30B-A3B-Q8_0.gguf"

# The context window the model loads with, and the size agents compact
# against (context_size). 32k: a 4096 window is smaller than an agent's own
# system prompt and tools, and compacted on every turn.
CONTEXT_SIZE = 32768

# Qwen3 model card, thinking mode (https://huggingface.co/Qwen/Qwen3-30B-A3B).
SAMPLING_DEFAULTS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
# The LLMInput sampling fields llama.cpp's create_chat_completion takes by the same name.
LLAMA_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty", "seed")

class AppInput(LLMInput):
    """Qwen3 30B A3B input model with image and tools support."""
    system_prompt: str = Field(
        description="The system prompt to use for the model",
        default="You are Qwen3, a helpful and knowledgeable AI assistant.",
    )
    context_size: int = Field(default=CONTEXT_SIZE)

class AppOutput(LLMOutput):
    """Qwen3 30B A3B output model with token usage and timing information."""
    pass





def log_layers(model: Llama):
    total_layers = model.n_layer
    print(f"Total layers: {total_layers}")
    device_layers = {
        0: 0,  # CPU
        1: 0,  # GPU
        2: 0,  # ACCEL
    }
    for i in range(total_layers):
        dev_layer = model.dev_layer(i)
        # Use the enum value (integer) as the key
        dev_layer_value = int(dev_layer.value)
        device_layers[dev_layer_value] += 1
    print(f"Layers on CPU: {device_layers[0]}, GPU: {device_layers[1]}, ACCEL: {device_layers[2]}")

class App(OpenAIChatMixin, BaseApp):
    def __init__(self):
        super().__init__()
        self.last_context_size = None

    async def setup(self, metadata):
        n_ctx = CONTEXT_SIZE
        self.last_context_size = n_ctx

        print("Downloading and initializing Qwen3 model...")
        self.model = Llama.from_pretrained(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME,
            verbose=False,
            n_gpu_layers=-1,
            n_ctx=n_ctx,
        )
        print("Model initialization complete!")
        log_layers(self.model)

    async def run(self, input_data: AppInput) -> AsyncGenerator[Union[LLMDelta, AppOutput], None]:
        # This model's llama.cpp chat handler has no tool-calling support;
        # llama-cpp-python would silently drop tools. Reject instead.
        if input_data.tools or (input_data.tool_choice and input_data.tool_choice.mode in (ToolChoiceMode.REQUIRED, ToolChoiceMode.FUNCTION)):
            raise ValueError("qwen3-30b-a3b does not support tool calling (tools / tool_choice)")
        # If context_size changed, re-setup the model
        if not hasattr(self, 'last_context_size') or input_data.context_size != self.last_context_size:
            print(f"Context size changed (was {getattr(self, 'last_context_size', None)}, now {input_data.context_size}), triggering re-setup.")
            self.model.recreate_context(
                n_ctx=input_data.context_size,
            )

        # Build messages using SDK helper
        messages = build_messages(input_data)

        # Create transformer instance with our output class
        transformer = ResponseTransformer(output_cls=AppOutput)

        # Stream generate with user-specified parameters using SDK helper
        generator = stream_generate(
            model=self.model,
            messages=messages,
            transformer=transformer,
            # The caller's sampling over the model's recommended; llama.cpp's
            # generic defaults never apply.
            kwargs=sampling_params(input_data, SAMPLING_DEFAULTS, fields=LLAMA_SAMPLING_FIELDS),
            response_format=input_data.response_format,
            stop=['<end_of_turn>', '<eos>'],
            output_cls=AppOutput,
            with_deltas=True,
        )
        
        last_output = None
        try:
            for output, delta in generator:
                if delta is not None:
                    yield delta
                last_output = output
        except Exception as e:
            print(f"[ERROR] Exception caught in run method: {type(e).__name__}: {str(e)}")
            raise
        if last_output is not None:
            yield last_output

    async def unload(self):
        del self.model
        del self.chat_handler