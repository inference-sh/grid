# OpenRouter Provider

LLM apps via [OpenRouter](https://openrouter.ai) — one shared helper, one app per model.

## Adding a new model

```bash
./or-scaffold.sh <model-id> [app-dir]
```

Example:

```bash
./or-scaffold.sh anthropic/claude-sonnet-4.6 claude-sonnet-46
```

This will:

1. Run `belt app init <app-dir>` to create the proper app skeleton
2. Fetch the model's capabilities, pricing, and context length from the OpenRouter API
3. Overlay `inference.py`, `inf.yml`, `__init__.py`, and `requirements.txt`; `inf.yml` capabilities (`reasoning`, `image`, `file`) come from the model's supported parameters and input modalities
4. Symlink the shared `openrouter.py` helper
5. Generate `MODEL.md` with pricing and supported parameters

If `app-dir` is omitted, it derives one from the model ID (e.g. `anthropic/claude-sonnet-4.6` becomes `claude-sonnet-46`).

## How it works

All apps share a single `openrouter.py` helper (symlinked into each app dir) that handles streaming, tool calls, reasoning, and usage tracking. It also defines the app base: `OpenRouterChatApp` (setup, the delta-streaming run body, and the `openai` function), `OpenRouterInput` (LLMInput plus `cache_key`) and `OpenRouterOutput`. Each app's `inference.py` only sets `DEFAULT_MODEL`, declares `AppInput` (context size, sampling defaults) and a typed `run` that delegates to `self._stream`. A change to the run protocol edits `openrouter.py` and `or-scaffold.sh`, not every app.

## After scaffolding

1. Review `inf.yml` — update description and add card/thumbnail/banner images
2. Deploy: `cd <app-dir> && belt app deploy`
3. Test: `belt app run openrouter/<app-dir> --json --input '{"prompt":"hello"}'`

## Structure

```
openrouter/
├── openrouter.py          # Shared helper (streaming, tools, reasoning, usage)
├── or-scaffold.sh         # Scaffold script
├── MODELS.md              # Leaderboard pricing reference
├── README.md
├── claude-sonnet-46/      # One dir per model
│   ├── inference.py
│   ├── inf.yml
│   ├── __init__.py
│   ├── requirements.txt
│   ├── openrouter.py      # -> ../openrouter.py
│   └── MODEL.md
└── ...
```

## Sampling parameters and max_tokens

A request carries only what the caller set, plus the defaults an app declares
for its model. Nothing generic is filled in: `LLMInput` has no default for
`temperature`, `top_p` or `max_tokens`, and an unset field is not sent.

- **Unset and not declared:** OpenRouter applies the model author's
  `default_parameters` (see `https://openrouter.ai/api/v1/models`), and the
  routed provider its own defaults and output limit.
- **Declared:** where the vendor documents a recommendation that OpenRouter
  does not apply (its `default_parameters` are empty for the model), the app
  passes it as `sampling_defaults`. The caller's values win field by field.
- **max_tokens:** the caller's, or none. A limit above a provider's would also
  route around that provider.

Declared defaults are not schema defaults: a schema default is sent as if the
caller set it, and the agent form saves it into the agent. Declare them as a
constant and pass them to `_stream`:

```python
# Moonshot recommended (https://huggingface.co/moonshotai/Kimi-K2-Thinking).
SAMPLING_DEFAULTS = {"temperature": 1.0}

class AppInput(OpenRouterInput):
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Sampling temperature. Unset: 1.0, Moonshot's recommendation.")

class App(OpenRouterChatApp):
    async def run(self, input_data: AppInput):
        async for out in self._stream(input_data, AppOutput, DEFAULT_MODEL, sampling_defaults=SAMPLING_DEFAULTS):
            yield out
```

Mode-dependent recommendations (Qwen3 thinking / non-thinking, Kimi K2.5 and
K2.6 thinking / instant) pick the dict from `input_data.reasoning_effort`; see
qwen3-32b and kimi-k25.

| Model | Declared | Source |
|-------|----------|--------|
| Qwen3 32B | thinking 0.6 / 0.95 / top_k 20 / min_p 0; non-thinking 0.7 / 0.8 / 20 / 0 | [HF model card](https://huggingface.co/Qwen/Qwen3-32B) |
| Kimi K2 0905 | temperature 0.6 | [HF model card](https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905) |
| Kimi K2 Thinking | temperature 1.0 | [HF model card](https://huggingface.co/moonshotai/Kimi-K2-Thinking) |
| Kimi K2.5, K2.6 | thinking 1.0, instant 0.6; top_p 0.95 | [K2.5](https://huggingface.co/moonshotai/Kimi-K2.5), [K2.6](https://huggingface.co/moonshotai/Kimi-K2.6) model cards |
| Gemini, GLM, DeepSeek, others | none: OpenRouter applies the author's defaults | OpenRouter models API |

## Conversation cache key

The platform sets `cache_key` to the chat id on each of an agent's model
calls. `_build_request_body` sends it as `session_id` and `prompt_cache_key`
(at most 256 characters, OpenRouter's limit for `session_id`). OpenRouter
routes a session to one provider, unless `provider.order` is set, and passes
the provider a key derived from it, so the calls of one chat share a prompt
cache. `OpenRouterInput` declares the field until the apps' `inferencesh`
declares it on `LLMInput`.

## See also

- [MODELS.md](MODELS.md) — current leaderboard top 10 with pricing
