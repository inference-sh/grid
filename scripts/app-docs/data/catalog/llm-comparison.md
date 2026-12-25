# LLM comparison

121 LLM apps on inference.sh. Prices are USD per 1M tokens. Source: `.gen/catalog/models.json` (schema, metadata, pricing and checked description facts). `-` means the data does not state it.

| Skill | App | Provider | Family | Tier | Context | Max out | In | Out | Cached | Reasoning | Vision | Tools | Route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | `anthropic/claude-haiku-5-5` | Anthropic | Claude | fast | 1M | 128K | $0.10 | $0.50 | $0.01 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-haiku-4-5` | `anthropic/claude-haiku-4-5` | Anthropic | Claude | fast | 200K | 64K | $1.00 | $5.00 | $0.10 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-sonnet-5` | `anthropic/claude-sonnet-5` | Anthropic | Claude | mid | 1M | - | $2.00 | $10.00 | $0.20 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-sonnet-5-5` | `anthropic/claude-sonnet-5-5` | Anthropic | Claude | mid | 1M | 128K | $2.00 | $10.00 | $0.20 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-sonnet-4-6` | `anthropic/claude-sonnet-4-6` | Anthropic | Claude | mid | 1M | 64K | $3.00 | $15.00 | $0.30 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-opus-5-5` | `anthropic/claude-opus-5-5` | Anthropic | Claude | flagship | 1M | 128K | $4.00 | $20.00 | $0.20 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-opus-4-6` | `anthropic/claude-opus-4-6` | Anthropic | Claude | flagship | 1M | 128K | $5.00 | $25.00 | $0.50 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-opus-4-7` | `anthropic/claude-opus-4-7` | Anthropic | Claude | flagship | 1M | 128K | $5.00 | $25.00 | $0.50 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-opus-4-8` | `anthropic/claude-opus-4-8` | Anthropic | Claude | flagship | 1M | 128K | $5.00 | $25.00 | $0.50 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-opus-5` | `anthropic/claude-opus-5` | Anthropic | Claude | flagship | 1M | 128K | $5.00 | $25.00 | $0.50 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-fable-5` | `anthropic/claude-fable-5` | Anthropic | Claude | flagship | 1M | 128K | $10.00 | $50.00 | $1.00 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-fable-5-1` | `anthropic/claude-fable-5-1` | Anthropic | Claude | flagship | 1M | 128K | $10.00 | $50.00 | $0.25 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-mythos-5` | `anthropic/claude-mythos-5` | Anthropic | Claude | flagship | 1M | 128K | $10.00 | $50.00 | $1.00 | low/medium/high | yes | yes | direct API (anthropic) |
| `claude-code-fable-5` | `anthropic/claude-code-fable-5` | Anthropic | Claude | - | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-fable-5-1` | `anthropic/claude-code-fable-5-1` | Anthropic | Claude | - | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-haiku-4-5` | `anthropic/claude-code-haiku-4-5` | Anthropic | Claude | fast | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-haiku-5-5` | `anthropic/claude-code-haiku-5-5` | Anthropic | Claude | fast | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-opus-4-5` | `anthropic/claude-code-opus-4-5` | Anthropic | Claude | flagship | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-opus-4-6` | `anthropic/claude-code-opus-4-6` | Anthropic | Claude | flagship | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-opus-4-7` | `anthropic/claude-code-opus-4-7` | Anthropic | Claude | flagship | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-opus-4-8` | `anthropic/claude-code-opus-4-8` | Anthropic | Claude | flagship | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-opus-5` | `anthropic/claude-code-opus-5` | Anthropic | Claude | flagship | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-opus-5-5` | `anthropic/claude-code-opus-5-5` | Anthropic | Claude | flagship | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-sonnet-4-6` | `anthropic/claude-code-sonnet-4-6` | Anthropic | Claude | mid | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-sonnet-5` | `anthropic/claude-code-sonnet-5` | Anthropic | Claude | mid | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `claude-code-sonnet-5-5` | `anthropic/claude-code-sonnet-5-5` | Anthropic | Claude | mid | - | - | - | - | - | low/medium/high | yes | yes | BYOK: Claude Code |
| `d1-omni-600m` | `liquid/d1-omni-600m` | Liquid AI | d1 | - | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `decision-2-0-eos-0-8b` | `vllm-sr/decision-2-0-eos-0-8b` | vLLM Semantic Router | Decision | fast | 16,384 | - | $0.03 | $0. | - | - | - | - | inference.sh GPU |
| `decision-2-0-kai-0-6b` | `vllm-sr/decision-2-0-kai-0-6b` | vLLM Semantic Router | Decision | fast | 8,192 | - | $0.03 | $0. | - | - | - | - | inference.sh GPU |
| `decision-2-0-sol-2b` | `vllm-sr/decision-2-0-sol-2b` | vLLM Semantic Router | Decision | - | 16,384 | - | $0.04 | $0. | - | - | - | - | inference.sh GPU |
| `decision-2-0-lux-9b` | `vllm-sr/decision-2-0-lux-9b` | vLLM Semantic Router | Decision | - | 16,384 | - | $0.05 | $0. | - | - | - | - | inference.sh GPU |
| `decision-2-0-nox-4b` | `vllm-sr/decision-2-0-nox-4b` | vLLM Semantic Router | Decision | - | 16,384 | - | $0.08 | $0. | - | - | - | - | inference.sh GPU |
| `decision-2-0-vega-27b` | `vllm-sr/decision-2-0-vega-27b` | vLLM Semantic Router | Decision | flagship | 32K | - | $0.20 | $0. | - | - | - | - | inference.sh GPU |
| `d3-flash` | `vllm-sr/d3-flash` | vLLM Semantic Router | Decision | fast | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `d3-mini` | `vllm-sr/d3-mini` | vLLM Semantic Router | Decision | fast | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `d3-nano` | `vllm-sr/d3-nano` | vLLM Semantic Router | Decision | fast | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `vllm-sr-d3` | `vllm-sr/d3` | vLLM Semantic Router | Decision 3.0 | flagship | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `d3-edge` | `vllm-sr/d3-edge` | vLLM Semantic Router | Decision 3.0 | fast | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `d3-lite` | `vllm-sr/d3-lite` | vLLM Semantic Router | Decision 3.0 | fast | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `deepseek-v4-flash-0731` | `melious/deepseek-v4-flash-0731` | - | DeepSeek | fast | 1M | - | $0.11 | $0.28 | $0.023 | low/medium/high | yes | yes | direct API (melious) |
| `deepseek-v32` | `openrouter/deepseek-v32` | - | DeepSeek | - | - | - | $0.25 | $0.38 | - | low/medium/high | yes | yes | OpenRouter |
| `deepseek-v4-1-flash` | `melious/deepseek-v4-1-flash` | - | DeepSeek | fast | 1M | - | $0.23 | $1.14 | $0.011 | low/medium/high | yes | yes | direct API (melious) |
| `deepseek-v4-1-flash-1017` | `melious/deepseek-v4-1-flash-1017` | - | DeepSeek | fast | 1M | - | $0.34 | $1.36 | $0.034 | low/medium/high | yes | yes | direct API (melious) |
| `deepseek-v4-pro-0813` | `melious/deepseek-v4-pro-0813` | - | DeepSeek | flagship | 1M | - | - | - | - | low/medium/high | yes | yes | - |
| `gemini-2-5-flash-lite` | `google/gemini-2-5-flash-lite` | Google | Gemini | fast | 1M | - | $0.10 | $0.40 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-3-1-flash-lite` | `google/gemini-3-1-flash-lite` | Google | Gemini | fast | 1M | - | $0.25 | $1.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-2-5-flash` | `google/gemini-2-5-flash` | Google | Gemini | fast | 1M | - | $0.30 | $2.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-3-5-flash-lite` | `google/gemini-3-5-flash-lite` | Google | Gemini | fast | - | - | $0.30 | $2.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-3-flash-preview` | `openrouter/gemini-3-flash-preview` | - | Gemini | fast | - | - | $0.50 | $3.00 | $0.05 | low/medium/high | yes | yes | OpenRouter |
| `gemini-3-6-flash` | `google/gemini-3-6-flash` | Google | Gemini | fast | - | - | $1.50 | $7.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-3-7-flash` | `google/gemini-3-7-flash` | Google | Gemini | fast | 1M | - | $1.50 | $7.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-3-8-flash` | `google/gemini-3-8-flash` | Google | Gemini | fast | 1M | - | $1.50 | $7.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-4-hydrogen` | `google/gemini-4-hydrogen` | Google | Gemini | fast | 1M | - | $1.50 | $7.50 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-2-5-pro` | `google/gemini-2-5-pro` | Google | Gemini | flagship | 1M | - | $1.25 | $10.00 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-3-1-pro-preview` | `openrouter/gemini-3-1-pro-preview` | Google | Gemini | flagship | 1M | - | $2.00 | $12.00 | $0.20 | low/medium/high | yes | yes | OpenRouter |
| `gemini-4-neon` | `google/gemini-4-neon` | Google | Gemini | - | 1M | - | $3.00 | $15.00 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-4-argon` | `google/gemini-4-argon` | Google | Gemini | flagship | 1M | - | $4.00 | $20.00 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemini-4-carbon` | `google/gemini-4-carbon` | Google | Gemini | flagship | 1M | - | $4.00 | $20.00 | - | low/medium/high | yes | yes | direct API (Vertex AI) |
| `gemma-3-12b-it` | `maku/gemma-3-12b-it` | Google | Gemma | - | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `gemma-3-27b-it` | `maku/gemma-3-27b-it` | - | Gemma | - | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `gemma-3n-e4b-it` | `maku/gemma-3n-e4b-it` | - | Gemma | fast | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `glm-5-3-flash` | `melious/glm-5-3-flash` | ZAI | GLM | fast | 1M | - | $0.11 | $0.45 | $0.023 | low/medium/high | yes | yes | direct API (melious) |
| `glm-46` | `openrouter/glm-46` | - | GLM | - | - | - | $0.43 | $1.74 | - | low/medium/high | yes | yes | OpenRouter |
| `glm-5-3` | `melious/glm-5-3` | ZAI | GLM | - | 1M | - | $1.14 | $3.41 | $0.23 | low/medium/high | yes | yes | direct API (melious) |
| `openrouter-glm-5-2` | `openrouter/glm-5-2` | zhipu | GLM | flagship | 1M | - | $1.00 | $4.00 | - | low/medium/high | yes | yes | OpenRouter |
| `glm-5-2` | `melious/glm-5-2` | ZAI | GLM | - | 1M | - | $1.14 | $4.55 | $0.28 | low/medium/high | yes | yes | direct API (melious) |
| `glm-45-air` | `maku/glm-45-air` | - | GLM | fast | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `openai-decisions` | `openai/decisions` | OpenAI | GPT | - | - | - | $0.10 | $0. | - | - | yes | - | direct API (openai) |
| `gpt-oss-safeguard-20b` | `openrouter/gpt-oss-safeguard-20b` | - | GPT | - | - | - | $0.075 | $0.30 | $0.037 | low/medium/high | yes | yes | OpenRouter |
| `gpt-6-luna` | `openai/gpt-6-luna` | OpenAI | GPT | fast | 1M | 128K | $0.10 | $0.50 | $0.01 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-5-6-luna` | `openai/gpt-5-6-luna` | OpenAI | GPT | fast | 1M | 128K | $0.20 | $1.20 | $0.02 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-1-terra` | `openai/gpt-6-1-terra` | OpenAI | GPT | fast | 1050K | 128K | $1.00 | $5.00 | $0.05 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-1-sol` | `openai/gpt-6-1-sol` | OpenAI | GPT | flagship | 1M | 128K | $2.00 | $10.00 | $0.10 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-2-sol` | `openai/gpt-6-2-sol` | OpenAI | GPT | - | 1M | 128K | $2.00 | $10.00 | $0.10 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-sol` | `openai/gpt-6-sol` | OpenAI | GPT | mid | 1M | 128K | $2.00 | $10.00 | $0.20 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-5-6-terra` | `openai/gpt-5-6-terra` | OpenAI | GPT | mid | 1M | 128K | $2.00 | $12.00 | $0.20 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-5-6-sol` | `openai/gpt-5-6-sol` | OpenAI | GPT | flagship | 1M | 128K | $4.00 | $20.00 | $0.40 | low/medium/high | yes | yes | direct API (openai) |
| `openai-chat-latest` | `openai/chat-latest` | OpenAI | GPT | - | 400K | 128K | $5.00 | $30.00 | $0.50 | - | yes | yes | direct API (openai) |
| `gpt-6-2-astra-healthcare` | `openai/gpt-6-2-astra-healthcare` | OpenAI | GPT | - | 1050K | 128K | $8.00 | $40.00 | $0.40 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-3-astra` | `openai/gpt-6-3-astra` | OpenAI | GPT | flagship | 1050K | 128K | $8.00 | $40.00 | $0.40 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-3-astra-healthcare` | `openai/gpt-6-3-astra-healthcare` | OpenAI | GPT | - | 1050K | 128K | $8.00 | $40.00 | $0.40 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-6-astra` | `openai/gpt-6-astra` | OpenAI | GPT | flagship | 1M | 128K | $10.00 | $50.00 | $1.00 | low/medium/high | yes | yes | direct API (openai) |
| `gpt-5-5-cyber` | `openai/gpt-5-5-cyber` | OpenAI | GPT | - | 400K | - | - | - | - | low/medium/high | yes | yes | BYOK: OpenAI Daybreak API key |
| `gpt-5-6-cyber` | `openai/gpt-5-6-cyber` | OpenAI | GPT | - | 400K | - | - | - | - | low/medium/high | yes | yes | BYOK: OpenAI Daybreak API key |
| `gpt-6-1-sol-daybreak` | `openai/gpt-6-1-sol-daybreak` | OpenAI | GPT | - | 1M | - | - | - | - | low/medium/high | yes | yes | BYOK: OpenAI Daybreak API key |
| `gpt-6-astra-daybreak` | `openai/gpt-6-astra-daybreak` | OpenAI | GPT | - | 1M | - | - | - | - | low/medium/high | yes | yes | BYOK: OpenAI Daybreak API key |
| `gpt-6-luna-daybreak` | `openai/gpt-6-luna-daybreak` | OpenAI | GPT | - | 1M | - | - | - | - | low/medium/high | yes | yes | BYOK: OpenAI Daybreak |
| `gpt-6-sol-daybreak` | `openai/gpt-6-sol-daybreak` | OpenAI | GPT | - | 1M | - | - | - | - | low/medium/high | yes | yes | BYOK: OpenAI Daybreak |
| `grok-build-0-1` | `xai/grok-build-0-1` | xAI | Grok | - | 256K | - | $1.00 | $2.00 | $0.20 | low/medium/high | yes | yes | direct API (xai) |
| `grok-4-3` | `xai/grok-4-3` | xAI | Grok | fast | 1M | - | $1.25 | $2.50 | $0.20 | low/medium/high | yes | yes | direct API (xai) |
| `grok-4-7` | `xai/grok-4-7` | xAI | Grok | flagship | 500K | - | $2.00 | $6.00 | $0.50 | low/medium/high | yes | yes | direct API (xai) |
| `hy3-preview` | `openrouter/hy3-preview` | Tencent | Hunyuan | - | - | - | $0.18 | $0.60 | $0.06 | low/medium/high | yes | yes | OpenRouter |
| `kimi-k25` | `openrouter/kimi-k25` | Moonshot AI | Kimi | - | - | - | $0.40 | $1.90 | - | low/medium/high | yes | yes | OpenRouter |
| `kimi-k2` | `openrouter/kimi-k2` | Moonshot AI | Kimi | - | 262K | - | $0.60 | $2.50 | $0.60 | low/medium/high | yes | yes | OpenRouter |
| `kimi-k2-thinking` | `openrouter/kimi-k2-thinking` | - | Kimi | - | - | - | $0.60 | $2.50 | $0.15 | low/medium/high | yes | yes | OpenRouter |
| `kimi-k26` | `openrouter/kimi-k26` | - | Kimi | - | - | - | $0.75 | $3.50 | - | low/medium/high | yes | yes | OpenRouter |
| `kimi-k3` | `melious/kimi-k3` | Moonshot | Kimi | - | 1M | - | $3.18 | $15.91 | $0.80 | low/medium/high | yes | yes | direct API (melious) |
| `minimax-m-2-7-highspeed` | `minimax/m-2-7-highspeed` | MiniMax | MiniMax | fast | 200K | - | $0.30 | $1.20 | - | low/medium/high | yes | yes | direct API (minimax) |
| `minimax-m-25` | `openrouter/minimax-m-25` | - | MiniMax | - | - | - | - | - | - | low/medium/high | yes | yes | - |
| `phi-4-14b` | `maku/phi-4-14b` | Microsoft | Phi | - | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `qwen3-32b` | `openrouter/qwen3-32b` | - | Qwen | - | - | - | $0.08 | $0.28 | - | low/medium/high | yes | yes | OpenRouter |
| `qwen3-6-27b` | `melious/qwen3-6-27b` | - | Qwen | - | 262K | - | $0.23 | $1.36 | - | low/medium/high | yes | yes | direct API (melious) |
| `qwen3-30b-a3b` | `maku/qwen3-30b-a3b` | - | Qwen | fast | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `qwen3-8b` | `openrouter/qwen3-8b` | - | Qwen | - | - | - | - | - | - | low/medium/high | yes | yes | - |
| `xlam-2-32b-fc-r-i1` | `maku/xlam-2-32b-fc-r-i1` | - | xLAM | - | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `jev-9b` | `autotrust/jev-9b` | AutoTrust | - | - | - | - | $0.03 | $0. | - | - | yes | - | inference.sh GPU |
| `typesafe-jev` | `typesafe/jev` | TypeSafe | - | - | - | - | $0.042 | $0. | - | - | yes | - | direct API (typesafe) |
| `jev-27b-v1-1` | `autotrust/jev-27b-v1-1` | AutoTrust | - | - | - | - | $0.12 | $0. | - | - | yes | - | inference.sh GPU |
| `jev-27b-vl` | `autotrust/jev-27b-vl` | AutoTrust | - | - | - | - | $0.25 | $0. | - | - | yes | - | inference.sh GPU |
| `decider-v1-1-27b` | `perplexity/decider-v1-1-27b` | Perplexity | - | - | - | - | $0.30 | $0. | - | - | yes | - | inference.sh GPU |
| `minimax-m-2-7` | `minimax/m-2-7` | MiniMax | - | - | 200K | - | $0.30 | $1.20 | - | low/medium/high | yes | yes | direct API (minimax) |
| `minimax-m3` | `minimax/m3` | MiniMax | - | - | 1M | - | $0.30 | $1.20 | - | low/medium/high | yes | yes | direct API (minimax) |
| `melious-minimax-m3` | `melious/minimax-m3` | - | - | - | 1M | - | $0.45 | $2.27 | $0.11 | low/medium/high | yes | yes | direct API (melious) |
| `muse-wonder-1-0` | `meta/muse-wonder-1-0` | Meta | - | flagship | 1M | - | $4.00 | $20.00 | $0.20 | low/medium/high | yes | yes | direct API (meta-ai) |
| `d1-3b` | `liquid/d1-3b` | Liquid AI | - | - | - | - | - | - | - | - | yes | - | inference.sh GPU |
| `devstral-small-2505` | `maku/devstral-small-2505` | Mistral AI | - | fast | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `magistral-small-2506` | `maku/magistral-small-2506` | - | - | fast | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `mistral-small-3-2-24b-it-2506` | `maku/mistral-small-3-2-24b-it-2506` | - | - | fast | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `phi-4` | `maku/phi-4` | - | - | - | - | - | - | - | - | low/medium/high | yes | yes | inference.sh GPU |
| `intellect-3` | `openrouter/intellect-3` | - | - | - | - | - | - | - | - | low/medium/high | yes | yes | - |
| `decision-2-0-sol-2b-reasoning` | `vllm-sr/decision-2-0-sol-2b-reasoning` | vLLM Semantic Router | - | - | - | - | - | - | - | - | - | - | - |
