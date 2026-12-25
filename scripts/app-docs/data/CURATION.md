# App skill curation (proposed)

Source: `belt app list` (905 apps). Proposed include: 511. Excluded: 394.

## Rule

1. Include an app only if its team type is `system` (provider or official namespace).
2. Include only `public` apps (drops `team`, `unlisted`, `private`).
3. Exclude namespaces: `eval` (benchmark metrics for evaluation pipelines), `okaris` (team-only test apps).
4. Exclude maku flow-control nodes: array-element-switch, array-switch, boolean-switch, get-item-in-list, numerical-switch, string-switch, text-split, text-templating.
5. All personal-team namespaces are excluded (for example harkiratz, anarchistsid, plimsoll, vibe, nng).
6. Exclude aliases: listed apps that `belt app get` resolves to a different app.

## Included per group

| Group | Apps | Namespaces |
|---|---|---|
| video | 126 | bytedance 17, falai 15, pruna 13, maku 13, alibaba 9, klingai 8, heygen 7, pixverse 7, topaz 7, bria 5, pika 4, google 4, xai 4, mirage 4, runway 4, meta 1, atmee 1, bfl 1, minimax 1, veed 1 |
| image | 124 | maku 37, pruna 15, bria 13, klingai 9, google 6, bytedance 6, krea 6, openai 5, xai 4, alibaba 4, reve 3, patina 3, phota 3, falai 3, runway 2, bfl 1, letzai 1, minimax 1, microsoft 1, x 1 |
| llm | 121 | anthropic 26, openai 20, openrouter 15, vllm-sr 13, google 12, maku 11, melious 10, autotrust 3, xai 3, minimax 3, liquid 2, meta 1, perplexity 1, typesafe 1 |
| audio | 51 | elevenlabs 17, maku 12, inworld 6, minimax 4, xai 3, heygen 2, falai 2, bytedance 1, pika 1, fish-audio 1, openai 1, klingai 1 |
| social | 25 | x 25 |
| other | 24 | maku 19, indexmysite 3, bria 1, phota 1 |
| search | 22 | archive 4, you 4, exa 3, biorxiv 2, chemrxiv 2, arxiv 2, tavily 2, fastly 1, ceramic 1, maku 1 |
| 3d | 10 | maku 4, tripo 2, tencent 2, hyper3d 1, meshy 1 |
| productivity | 8 | google 8 |

## Included per namespace

| Namespace | Apps |
|---|---|
| maku | 97 |
| google | 30 |
| pruna | 28 |
| openai | 26 |
| anthropic | 26 |
| x | 26 |
| bytedance | 24 |
| falai | 20 |
| bria | 19 |
| klingai | 18 |
| elevenlabs | 17 |
| openrouter | 15 |
| xai | 14 |
| alibaba | 13 |
| vllm-sr | 13 |
| melious | 10 |
| heygen | 9 |
| minimax | 9 |
| pixverse | 7 |
| topaz | 7 |
| krea | 6 |
| runway | 6 |
| inworld | 6 |
| pika | 5 |
| mirage | 4 |
| archive | 4 |
| you | 4 |
| phota | 4 |
| indexmysite | 3 |
| autotrust | 3 |
| reve | 3 |
| patina | 3 |
| exa | 3 |
| meta | 2 |
| bfl | 2 |
| tripo | 2 |
| tencent | 2 |
| liquid | 2 |
| biorxiv | 2 |
| chemrxiv | 2 |
| arxiv | 2 |
| tavily | 2 |
| atmee | 1 |
| letzai | 1 |
| hyper3d | 1 |
| meshy | 1 |
| fish-audio | 1 |
| perplexity | 1 |
| typesafe | 1 |
| fastly | 1 |
| ceramic | 1 |
| microsoft | 1 |
| veed | 1 |

## Excluded

| Reason | Apps |
|---|---|
| visibility team | 105 |
| community: harkiratz | 59 |
| community: anarchistsid | 45 |
| community: plimsoll | 41 |
| visibility unlisted | 35 |
| community: vibe | 20 |
| community: 4bju-b3zt | 12 |
| community: user-gbrcu2wd | 12 |
| community: nng | 11 |
| alias: redirects to another app | 11 |
| flow-control node | 8 |
| benchmark metrics for evaluation pipelines | 7 |
| community: happy-father | 5 |
| community: pipegoods | 4 |
| visibility private | 3 |
| community: user-5fdc1a7n | 1 |
| community: ianference | 1 |
| community: hmtengineering | 1 |
| community: kiwkiw | 1 |
| community: user-d67zmiu8 | 1 |
| community: silly | 1 |
| community: techafresh | 1 |
| community: user-gsmo2ftj | 1 |
| community: user-emnas0lc | 1 |
| community: kamal3000 | 1 |
| community: conan_1985 | 1 |
| community: fuplus | 1 |
| community: adnan7899 | 1 |
| community: user-1ys4x7gr | 1 |
| community: user-t201wqfe | 1 |
| community: user-ssrusj7l | 1 |

## Aliases excluded

`belt app get` resolves these listed apps to another app. They would duplicate that app's page.

| Listed app | Resolves to |
|---|---|
| `anthropic/claude-sonnet-4-5` | `anthropic/claude-sonnet-5-5` |
| `google/gemini-omni-flash` | `google/gemini-omni-1-2-flash` |
| `openrouter/claude-haiku-45` | `anthropic/claude-haiku-4-5` |
| `openrouter/claude-opus-45` | `anthropic/claude-opus-4-5` |
| `openrouter/claude-opus-46` | `anthropic/claude-opus-4-6` |
| `openrouter/claude-opus-47` | `anthropic/claude-opus-4-7` |
| `openrouter/claude-sonnet-45` | `anthropic/claude-sonnet-5-5` |
| `openrouter/claude-sonnet-46` | `anthropic/claude-sonnet-4-6` |
| `openrouter/gemini-3-pro-preview` | `openrouter/gemini-3-1-pro-preview` |
| `openrouter/minimax-m-27` | `minimax/m-2-7` |
| `openrouter/minimax-m3` | `minimax/m3` |

## Replaced hand-written skills

These generated app skills take the plain name of a hand-written skill in `tools/`. In the v2 tree the generated skill replaces it. The files in `tools/` stay unchanged.

| Skill name | App | Hand-written file |
|---|---|---|
| qwen-image-2 | `alibaba/qwen-image-2` | `tools/image/qwen-image-2/SKILL.md` |
| qwen-image-2-pro | `alibaba/qwen-image-2-pro` | `tools/image/qwen-image-2-pro/SKILL.md` |
| elevenlabs-dubbing | `elevenlabs/dubbing` | `tools/audio/elevenlabs-dubbing/SKILL.md` |
| elevenlabs-music | `elevenlabs/music` | `tools/audio/elevenlabs-music/SKILL.md` |
| elevenlabs-sound-effects | `elevenlabs/sound-effects` | `tools/audio/elevenlabs-sound-effects/SKILL.md` |
| elevenlabs-stt | `elevenlabs/stt` | `tools/audio/elevenlabs-stt/SKILL.md` |
| elevenlabs-tts | `elevenlabs/tts` | `tools/audio/elevenlabs-tts/SKILL.md` |
| elevenlabs-voice-changer | `elevenlabs/voice-changer` | `tools/audio/elevenlabs-voice-changer/SKILL.md` |
| elevenlabs-voice-isolator | `elevenlabs/voice-isolator` | `tools/audio/elevenlabs-voice-isolator/SKILL.md` |
| agent-browser | `maku/agent-browser` | `tools/utilities/agent-browser/SKILL.md` |
| python-executor | `maku/python-executor` | `tools/utilities/python-executor/SKILL.md` |
| remotion-render | `maku/remotion-render` | `tools/video/remotion-render/SKILL.md` |
| p-image | `pruna/p-image` | `tools/image/p-image/SKILL.md` |
| p-video | `pruna/p-video` | `tools/video/p-video/SKILL.md` |
| p-video-avatar | `pruna/p-video-avatar` | `tools/video/p-video-avatar/SKILL.md` |

## Review before full generation

- All llm apps stay (SEO), minus aliases. Each LLM page gets computed sections from `.gen/catalog/models.json`.
- Older model versions are kept (for example seedance-1-0-pro next to seedance-2-6). Consider dropping superseded versions.
- `anthropic/claude-code-*` apps (13) duplicate the plain Claude chat apps with a different runtime.
- `vllm-sr`, `autotrust`, `typesafe`, `perplexity` decision models are grouped under llm.

## Proposed include list

| App | Group | Skill name |
|---|---|---|
| `hyper3d/rodin-gen-2-5` | 3d | rodin-gen-2-5 |
| `maku/hunyuan-image-to-3d` | 3d | hunyuan-image-to-3d |
| `maku/hunyuan-image-to-3d-2` | 3d | hunyuan-image-to-3d-2 |
| `maku/rodin-3d-generator` | 3d | rodin-3d-generator |
| `maku/tokenrig` | 3d | tokenrig |
| `meshy/meshy-7-1` | 3d | meshy-7-1 |
| `tencent/hunyuan-3d-3-1` | 3d | hunyuan-3d-3-1 |
| `tencent/hunyuan-3d-auto-rigging` | 3d | hunyuan-3d-auto-rigging |
| `tripo/tripo-3-1` | 3d | tripo-3-1 |
| `tripo/tripo-rig` | 3d | tripo-rig |
| `bytedance/seed-audio-1-5` | audio | seed-audio-1-5 |
| `elevenlabs/dubbing` | audio | elevenlabs-dubbing |
| `elevenlabs/eleven-flash-v2-5` | audio | eleven-flash-v2-5 |
| `elevenlabs/eleven-multilingual-v2` | audio | eleven-multilingual-v2 |
| `elevenlabs/eleven-v3` | audio | eleven-v3 |
| `elevenlabs/eleven-v4` | audio | eleven-v4 |
| `elevenlabs/eleven-v4-turbo` | audio | eleven-v4-turbo |
| `elevenlabs/forced-alignment` | audio | elevenlabs-forced-alignment |
| `elevenlabs/music` | audio | elevenlabs-music |
| `elevenlabs/sound-effects` | audio | elevenlabs-sound-effects |
| `elevenlabs/stt` | audio | elevenlabs-stt |
| `elevenlabs/text-to-dialogue` | audio | elevenlabs-text-to-dialogue |
| `elevenlabs/tts` | audio | elevenlabs-tts |
| `elevenlabs/voice-changer` | audio | elevenlabs-voice-changer |
| `elevenlabs/voice-clone` | audio | elevenlabs-voice-clone |
| `elevenlabs/voice-design` | audio | elevenlabs-voice-design |
| `elevenlabs/voice-isolator` | audio | elevenlabs-voice-isolator |
| `elevenlabs/voice-remix` | audio | elevenlabs-voice-remix |
| `falai/dia-tts` | audio | dia-tts |
| `falai/kokoro-tts` | audio | kokoro-tts |
| `fish-audio/drama-3` | audio | drama-3 |
| `heygen/text-to-speech` | audio | heygen-text-to-speech |
| `heygen/voice-clone` | audio | heygen-voice-clone |
| `inworld/speech-to-text` | audio | inworld-speech-to-text |
| `inworld/text-to-speech-1-5-max` | audio | inworld-text-to-speech-1-5-max |
| `inworld/text-to-speech-1-5-mini` | audio | inworld-text-to-speech-1-5-mini |
| `inworld/text-to-speech-2` | audio | inworld-text-to-speech-2 |
| `inworld/voice-cloning` | audio | inworld-voice-cloning |
| `inworld/voice-design` | audio | inworld-voice-design |
| `klingai/video-to-audio` | audio | kling-video-to-audio |
| `maku/audio-x` | audio | audio-x |
| `maku/audioseal` | audio | audioseal |
| `maku/chatterbox` | audio | chatterbox |
| `maku/dia-tts` | audio | maku-dia-tts |
| `maku/diffrythm` | audio | diffrythm |
| `maku/dramabox` | audio | dramabox |
| `maku/higgs-audio` | audio | higgs-audio |
| `maku/kokoro-tts` | audio | maku-kokoro-tts |
| `maku/mmaudio` | audio | mmaudio |
| `maku/omnivoice` | audio | omnivoice |
| `maku/tencent-song-generation` | audio | tencent-song-generation |
| `maku/video-downloader` | audio | video-downloader |
| `minimax/music-3-0` | audio | minimax-music-3-0 |
| `minimax/music-cover` | audio | minimax-music-cover |
| `minimax/speech-2-8-hd` | audio | minimax-speech-2-8-hd |
| `minimax/speech-2-8-turbo` | audio | minimax-speech-2-8-turbo |
| `openai/gpt-transcribe` | audio | openai-gpt-transcribe |
| `pika/pika-h3-flex-audio-stems` | audio | pika-h3-flex-audio-stems |
| `xai/grok-stt` | audio | xai-grok-stt |
| `xai/grok-tts` | audio | xai-grok-tts |
| `xai/grok-voice` | audio | xai-grok-voice |
| `alibaba/qwen-image-2` | image | qwen-image-2 |
| `alibaba/qwen-image-2-pro` | image | qwen-image-2-pro |
| `alibaba/wan-2-7-image` | image | wan-2-7-image |
| `alibaba/wan-2-7-image-pro` | image | wan-2-7-image-pro |
| `bfl/flux-3-1-image` | image | flux-3-1-image |
| `bria/ads-generate` | image | bria-ads-generate |
| `bria/edit` | image | bria-edit |
| `bria/erase` | image | bria-erase |
| `bria/expand` | image | bria-expand |
| `bria/gen-fill` | image | bria-gen-fill |
| `bria/generate` | image | bria-generate |
| `bria/generate-lite` | image | bria-generate-lite |
| `bria/increase-resolution` | image | bria-increase-resolution |
| `bria/product-cutout` | image | bria-product-cutout |
| `bria/product-packshot` | image | bria-product-packshot |
| `bria/product-shadow` | image | bria-product-shadow |
| `bria/replace-background` | image | bria-replace-background |
| `bria/rmbg` | image | bria-rmbg |
| `bytedance/seedream-3-0-t2i` | image | seedream-3-0-t2i |
| `bytedance/seedream-4-0` | image | seedream-4-0 |
| `bytedance/seedream-4-5` | image | seedream-4-5 |
| `bytedance/seedream-5-5` | image | seedream-5-5 |
| `bytedance/seedream-5-lite` | image | seedream-5-lite |
| `bytedance/seedream-5-pro` | image | seedream-5-pro |
| `falai/flux-2-klein-lora` | image | flux-2-klein-lora |
| `falai/flux-dev-lora` | image | flux-dev-lora |
| `falai/imagine-art-1-5-pro-preview` | image | imagine-art-1-5-pro-preview |
| `google/gemini-2-5-flash-image` | image | gemini-2-5-flash-image |
| `google/gemini-3-1-flash-image` | image | gemini-3-1-flash-image |
| `google/gemini-3-1-flash-lite-image` | image | gemini-3-1-flash-lite-image |
| `google/gemini-3-pro-image` | image | gemini-3-pro-image |
| `google/gemini-nano-banana-2-1` | image | gemini-nano-banana-2-1 |
| `google/gemini-nano-banana-3` | image | gemini-nano-banana-3 |
| `klingai/image-3o` | image | kling-image-3o |
| `klingai/image-o1` | image | kling-image-o1 |
| `klingai/image-v1` | image | kling-image-v1 |
| `klingai/image-v1-5` | image | kling-image-v1-5 |
| `klingai/image-v2` | image | kling-image-v2 |
| `klingai/image-v2-1` | image | kling-image-v2-1 |
| `klingai/image-v3` | image | kling-image-v3 |
| `klingai/image-v4` | image | kling-image-v4 |
| `klingai/virtual-tryon` | image | kling-virtual-tryon |
| `krea/krea-2-large` | image | krea-2-large |
| `krea/krea-2-large-train` | image | krea-2-large-train |
| `krea/krea-2-medium` | image | krea-2-medium |
| `krea/krea-2-medium-train` | image | krea-2-medium-train |
| `krea/krea-2-medium-turbo` | image | krea-2-medium-turbo |
| `krea/krea-2-medium-turbo-train` | image | krea-2-medium-turbo-train |
| `letzai/upscaler` | image | letzai-upscaler |
| `maku/bagel` | image | bagel |
| `maku/birefnet` | image | birefnet |
| `maku/bytedance-uso` | image | bytedance-uso |
| `maku/chroma-1-hd` | image | chroma-1-hd |
| `maku/cogview4-6b` | image | cogview4-6b |
| `maku/falconsai-nsfw-detection` | image | falconsai-nsfw-detection |
| `maku/flux-1-dev` | image | flux-1-dev |
| `maku/flux-1-dev-controlnet-union` | image | flux-1-dev-controlnet-union |
| `maku/flux-1-dev-upscaler` | image | flux-1-dev-upscaler |
| `maku/flux-1-fill` | image | flux-1-fill |
| `maku/flux-1-kontext-dev` | image | flux-1-kontext-dev |
| `maku/flux-1-krea-dev` | image | flux-1-krea-dev |
| `maku/flux-1-srpo-dev` | image | flux-1-srpo-dev |
| `maku/hidream-e1-full` | image | hidream-e1-full |
| `maku/hidream-i1` | image | hidream-i1 |
| `maku/hidream-i1-dev` | image | hidream-i1-dev |
| `maku/hidream-i1-fast` | image | hidream-i1-fast |
| `maku/hidream-i1-full` | image | hidream-i1-full |
| `maku/image-resize` | image | image-resize |
| `maku/omni-try` | image | omni-try |
| `maku/omni-zero` | image | omni-zero |
| `maku/qr-code-generator` | image | qr-code-generator |
| `maku/qwen-image` | image | qwen-image |
| `maku/qwen-image-edit` | image | qwen-image-edit |
| `maku/qwen-image-edit-lightning` | image | qwen-image-edit-lightning |
| `maku/qwen-image-edit-lightning-plus` | image | qwen-image-edit-lightning-plus |
| `maku/qwen-image-edit-plus` | image | qwen-image-edit-plus |
| `maku/qwen-image-lightning` | image | qwen-image-lightning |
| `maku/real-esrgan` | image | real-esrgan |
| `maku/sd-inpainting` | image | sd-inpainting |
| `maku/sdxl` | image | sdxl |
| `maku/sdxl-controlnet` | image | sdxl-controlnet |
| `maku/sdxl-inpainting` | image | sdxl-inpainting |
| `maku/stitch-images` | image | stitch-images |
| `maku/thera` | image | thera |
| `maku/z-image` | image | z-image |
| `maku/z-image-turbo` | image | z-image-turbo |
| `microsoft/mai-image-2-5` | image | mai-image-2-5 |
| `minimax/h3-image` | image | h3-image |
| `openai/gpt-image-2` | image | gpt-image-2 |
| `openai/gpt-image-2-5-flare` | image | gpt-image-2-5-flare |
| `openai/gpt-image-2-5-sunburst` | image | gpt-image-2-5-sunburst |
| `openai/gpt-image-2-6-flare` | image | gpt-image-2-6-flare |
| `openai/gpt-image-2-6-sunburst` | image | gpt-image-2-6-sunburst |
| `patina/extract-material` | image | patina-extract-material |
| `patina/image-to-material` | image | patina-image-to-material |
| `patina/text-to-material` | image | patina-text-to-material |
| `phota/edit` | image | phota-edit |
| `phota/enhance` | image | phota-enhance |
| `phota/generate` | image | phota-generate |
| `pruna/flux-2-klein-4b` | image | flux-2-klein-4b |
| `pruna/flux-dev` | image | flux-dev |
| `pruna/flux-dev-lora` | image | pruna-flux-dev-lora |
| `pruna/p-image` | image | p-image |
| `pruna/p-image-edit` | image | p-image-edit |
| `pruna/p-image-edit-lora` | image | p-image-edit-lora |
| `pruna/p-image-ideogram` | image | p-image-ideogram |
| `pruna/p-image-lora` | image | p-image-lora |
| `pruna/p-image-upscale` | image | p-image-upscale |
| `pruna/qwen-image` | image | pruna-qwen-image |
| `pruna/qwen-image-edit-plus` | image | pruna-qwen-image-edit-plus |
| `pruna/qwen-image-fast` | image | qwen-image-fast |
| `pruna/wan-image-small` | image | wan-image-small |
| `pruna/z-image-turbo` | image | pruna-z-image-turbo |
| `pruna/z-image-turbo-lora` | image | z-image-turbo-lora |
| `reve/create` | image | reve-create |
| `reve/edit` | image | reve-edit |
| `reve/remix` | image | reve-remix |
| `runway/gen-4-image` | image | gen-4-image |
| `runway/gen-4-image-turbo` | image | gen-4-image-turbo |
| `x/post-render` | image | x-post-render |
| `xai/grok-imagine-image` | image | xai-grok-imagine-image |
| `xai/grok-imagine-image-2-0` | image | grok-imagine-image-2-0 |
| `xai/grok-imagine-image-pro` | image | xai-grok-imagine-image-pro |
| `xai/grok-imagine-image-quality` | image | xai-grok-imagine-image-quality |
| `anthropic/claude-code-fable-5` | llm | claude-code-fable-5 |
| `anthropic/claude-code-fable-5-1` | llm | claude-code-fable-5-1 |
| `anthropic/claude-code-haiku-4-5` | llm | claude-code-haiku-4-5 |
| `anthropic/claude-code-haiku-5-5` | llm | claude-code-haiku-5-5 |
| `anthropic/claude-code-opus-4-5` | llm | claude-code-opus-4-5 |
| `anthropic/claude-code-opus-4-6` | llm | claude-code-opus-4-6 |
| `anthropic/claude-code-opus-4-7` | llm | claude-code-opus-4-7 |
| `anthropic/claude-code-opus-4-8` | llm | claude-code-opus-4-8 |
| `anthropic/claude-code-opus-5` | llm | claude-code-opus-5 |
| `anthropic/claude-code-opus-5-5` | llm | claude-code-opus-5-5 |
| `anthropic/claude-code-sonnet-4-6` | llm | claude-code-sonnet-4-6 |
| `anthropic/claude-code-sonnet-5` | llm | claude-code-sonnet-5 |
| `anthropic/claude-code-sonnet-5-5` | llm | claude-code-sonnet-5-5 |
| `anthropic/claude-fable-5` | llm | claude-fable-5 |
| `anthropic/claude-fable-5-1` | llm | claude-fable-5-1 |
| `anthropic/claude-haiku-4-5` | llm | claude-haiku-4-5 |
| `anthropic/claude-haiku-5-5` | llm | claude-haiku-5-5 |
| `anthropic/claude-mythos-5` | llm | claude-mythos-5 |
| `anthropic/claude-opus-4-6` | llm | claude-opus-4-6 |
| `anthropic/claude-opus-4-7` | llm | claude-opus-4-7 |
| `anthropic/claude-opus-4-8` | llm | claude-opus-4-8 |
| `anthropic/claude-opus-5` | llm | claude-opus-5 |
| `anthropic/claude-opus-5-5` | llm | claude-opus-5-5 |
| `anthropic/claude-sonnet-4-6` | llm | claude-sonnet-4-6 |
| `anthropic/claude-sonnet-5` | llm | claude-sonnet-5 |
| `anthropic/claude-sonnet-5-5` | llm | claude-sonnet-5-5 |
| `autotrust/jev-27b-v1-1` | llm | jev-27b-v1-1 |
| `autotrust/jev-27b-vl` | llm | jev-27b-vl |
| `autotrust/jev-9b` | llm | jev-9b |
| `google/gemini-2-5-flash` | llm | gemini-2-5-flash |
| `google/gemini-2-5-flash-lite` | llm | gemini-2-5-flash-lite |
| `google/gemini-2-5-pro` | llm | gemini-2-5-pro |
| `google/gemini-3-1-flash-lite` | llm | gemini-3-1-flash-lite |
| `google/gemini-3-5-flash-lite` | llm | gemini-3-5-flash-lite |
| `google/gemini-3-6-flash` | llm | gemini-3-6-flash |
| `google/gemini-3-7-flash` | llm | gemini-3-7-flash |
| `google/gemini-3-8-flash` | llm | gemini-3-8-flash |
| `google/gemini-4-argon` | llm | gemini-4-argon |
| `google/gemini-4-carbon` | llm | gemini-4-carbon |
| `google/gemini-4-hydrogen` | llm | gemini-4-hydrogen |
| `google/gemini-4-neon` | llm | gemini-4-neon |
| `liquid/d1-3b` | llm | d1-3b |
| `liquid/d1-omni-600m` | llm | d1-omni-600m |
| `maku/devstral-small-2505` | llm | devstral-small-2505 |
| `maku/gemma-3-12b-it` | llm | gemma-3-12b-it |
| `maku/gemma-3-27b-it` | llm | gemma-3-27b-it |
| `maku/gemma-3n-e4b-it` | llm | gemma-3n-e4b-it |
| `maku/glm-45-air` | llm | glm-45-air |
| `maku/magistral-small-2506` | llm | magistral-small-2506 |
| `maku/mistral-small-3-2-24b-it-2506` | llm | mistral-small-3-2-24b-it-2506 |
| `maku/phi-4` | llm | phi-4 |
| `maku/phi-4-14b` | llm | phi-4-14b |
| `maku/qwen3-30b-a3b` | llm | qwen3-30b-a3b |
| `maku/xlam-2-32b-fc-r-i1` | llm | xlam-2-32b-fc-r-i1 |
| `melious/deepseek-v4-1-flash` | llm | deepseek-v4-1-flash |
| `melious/deepseek-v4-1-flash-1017` | llm | deepseek-v4-1-flash-1017 |
| `melious/deepseek-v4-flash-0731` | llm | deepseek-v4-flash-0731 |
| `melious/deepseek-v4-pro-0813` | llm | deepseek-v4-pro-0813 |
| `melious/glm-5-2` | llm | glm-5-2 |
| `melious/glm-5-3` | llm | glm-5-3 |
| `melious/glm-5-3-flash` | llm | glm-5-3-flash |
| `melious/kimi-k3` | llm | kimi-k3 |
| `melious/minimax-m3` | llm | melious-minimax-m3 |
| `melious/qwen3-6-27b` | llm | qwen3-6-27b |
| `meta/muse-wonder-1-0` | llm | muse-wonder-1-0 |
| `minimax/m-2-7` | llm | minimax-m-2-7 |
| `minimax/m-2-7-highspeed` | llm | minimax-m-2-7-highspeed |
| `minimax/m3` | llm | minimax-m3 |
| `openai/chat-latest` | llm | openai-chat-latest |
| `openai/decisions` | llm | openai-decisions |
| `openai/gpt-5-5-cyber` | llm | gpt-5-5-cyber |
| `openai/gpt-5-6-cyber` | llm | gpt-5-6-cyber |
| `openai/gpt-5-6-luna` | llm | gpt-5-6-luna |
| `openai/gpt-5-6-sol` | llm | gpt-5-6-sol |
| `openai/gpt-5-6-terra` | llm | gpt-5-6-terra |
| `openai/gpt-6-1-sol` | llm | gpt-6-1-sol |
| `openai/gpt-6-1-sol-daybreak` | llm | gpt-6-1-sol-daybreak |
| `openai/gpt-6-1-terra` | llm | gpt-6-1-terra |
| `openai/gpt-6-2-astra-healthcare` | llm | gpt-6-2-astra-healthcare |
| `openai/gpt-6-2-sol` | llm | gpt-6-2-sol |
| `openai/gpt-6-3-astra` | llm | gpt-6-3-astra |
| `openai/gpt-6-3-astra-healthcare` | llm | gpt-6-3-astra-healthcare |
| `openai/gpt-6-astra` | llm | gpt-6-astra |
| `openai/gpt-6-astra-daybreak` | llm | gpt-6-astra-daybreak |
| `openai/gpt-6-luna` | llm | gpt-6-luna |
| `openai/gpt-6-luna-daybreak` | llm | gpt-6-luna-daybreak |
| `openai/gpt-6-sol` | llm | gpt-6-sol |
| `openai/gpt-6-sol-daybreak` | llm | gpt-6-sol-daybreak |
| `openrouter/deepseek-v32` | llm | deepseek-v32 |
| `openrouter/gemini-3-1-pro-preview` | llm | gemini-3-1-pro-preview |
| `openrouter/gemini-3-flash-preview` | llm | gemini-3-flash-preview |
| `openrouter/glm-46` | llm | glm-46 |
| `openrouter/glm-5-2` | llm | openrouter-glm-5-2 |
| `openrouter/gpt-oss-safeguard-20b` | llm | gpt-oss-safeguard-20b |
| `openrouter/hy3-preview` | llm | hy3-preview |
| `openrouter/intellect-3` | llm | intellect-3 |
| `openrouter/kimi-k2` | llm | kimi-k2 |
| `openrouter/kimi-k2-thinking` | llm | kimi-k2-thinking |
| `openrouter/kimi-k25` | llm | kimi-k25 |
| `openrouter/kimi-k26` | llm | kimi-k26 |
| `openrouter/minimax-m-25` | llm | minimax-m-25 |
| `openrouter/qwen3-32b` | llm | qwen3-32b |
| `openrouter/qwen3-8b` | llm | qwen3-8b |
| `perplexity/decider-v1-1-27b` | llm | decider-v1-1-27b |
| `typesafe/jev` | llm | typesafe-jev |
| `vllm-sr/d3` | llm | vllm-sr-d3 |
| `vllm-sr/d3-edge` | llm | d3-edge |
| `vllm-sr/d3-flash` | llm | d3-flash |
| `vllm-sr/d3-lite` | llm | d3-lite |
| `vllm-sr/d3-mini` | llm | d3-mini |
| `vllm-sr/d3-nano` | llm | d3-nano |
| `vllm-sr/decision-2-0-eos-0-8b` | llm | decision-2-0-eos-0-8b |
| `vllm-sr/decision-2-0-kai-0-6b` | llm | decision-2-0-kai-0-6b |
| `vllm-sr/decision-2-0-lux-9b` | llm | decision-2-0-lux-9b |
| `vllm-sr/decision-2-0-nox-4b` | llm | decision-2-0-nox-4b |
| `vllm-sr/decision-2-0-sol-2b` | llm | decision-2-0-sol-2b |
| `vllm-sr/decision-2-0-sol-2b-reasoning` | llm | decision-2-0-sol-2b-reasoning |
| `vllm-sr/decision-2-0-vega-27b` | llm | decision-2-0-vega-27b |
| `xai/grok-4-3` | llm | grok-4-3 |
| `xai/grok-4-7` | llm | grok-4-7 |
| `xai/grok-build-0-1` | llm | grok-build-0-1 |
| `bria/structured-prompt` | other | bria-structured-prompt |
| `indexmysite/ai-visibility-check` | other | indexmysite-ai-visibility-check |
| `indexmysite/google-index-check` | other | indexmysite-google-index-check |
| `indexmysite/indexing` | other | indexmysite-indexing |
| `maku/agent-browser` | other | agent-browser |
| `maku/bounce-repeat-videos` | other | bounce-repeat-videos |
| `maku/caption-videos` | other | caption-videos |
| `maku/deepseek-ocr` | other | deepseek-ocr |
| `maku/deepseek-ocr-2` | other | deepseek-ocr-2 |
| `maku/extract-media-duration` | other | extract-media-duration |
| `maku/flux-2-klein` | other | flux-2-klein |
| `maku/harrier-oss-v1` | other | harrier-oss-v1 |
| `maku/html-to-image` | other | html-to-image |
| `maku/http` | other | http |
| `maku/ltx-video-2` | other | ltx-video-2 |
| `maku/markdown-to-word` | other | markdown-to-word |
| `maku/mask-image` | other | mask-image |
| `maku/media-analyzer` | other | media-analyzer |
| `maku/python-executor` | other | python-executor |
| `maku/shell` | other | shell |
| `maku/text-to-file` | other | text-to-file |
| `maku/video-audio-extractor` | other | video-audio-extractor |
| `maku/video-audio-merger` | other | video-audio-merger |
| `phota/train` | other | phota-train |
| `google/analytics` | productivity | google-analytics |
| `google/calendar` | productivity | google-calendar |
| `google/docs` | productivity | google-docs |
| `google/drive` | productivity | google-drive |
| `google/gmail` | productivity | google-gmail |
| `google/search-console` | productivity | google-search-console |
| `google/sheets` | productivity | google-sheets |
| `google/slides` | productivity | google-slides |
| `archive/download` | search | archive-download |
| `archive/metadata` | search | archive-metadata |
| `archive/search` | search | archive-search |
| `archive/wayback` | search | archive-wayback |
| `arxiv/paper` | search | arxiv-paper |
| `arxiv/search` | search | arxiv-search |
| `biorxiv/paper` | search | biorxiv-paper |
| `biorxiv/search` | search | biorxiv-search |
| `ceramic/search` | search | ceramic-search |
| `chemrxiv/paper` | search | chemrxiv-paper |
| `chemrxiv/search` | search | chemrxiv-search |
| `exa/answer` | search | exa-answer |
| `exa/extract` | search | exa-extract |
| `exa/search` | search | exa-search |
| `fastly/domain-search` | search | fastly-domain-search |
| `maku/search-assistant` | search | search-assistant |
| `tavily/extract` | search | tavily-extract |
| `tavily/search-assistant` | search | tavily-search-assistant |
| `you/contents` | search | you-contents |
| `you/finance-research` | search | you-finance-research |
| `you/research` | search | you-research |
| `you/search` | search | you-search |
| `x/article-publish` | social | x-article-publish |
| `x/bookmark-add` | social | x-bookmark-add |
| `x/bookmark-remove` | social | x-bookmark-remove |
| `x/bookmarks-list` | social | x-bookmarks-list |
| `x/dm-list` | social | x-dm-list |
| `x/dm-send` | social | x-dm-send |
| `x/followers-list` | social | x-followers-list |
| `x/following-list` | social | x-following-list |
| `x/post-analytics` | social | x-post-analytics |
| `x/post-create` | social | x-post-create |
| `x/post-delete` | social | x-post-delete |
| `x/post-get` | social | x-post-get |
| `x/post-like` | social | x-post-like |
| `x/post-likers` | social | x-post-likers |
| `x/post-quotes` | social | x-post-quotes |
| `x/post-retweet` | social | x-post-retweet |
| `x/post-search` | social | x-post-search |
| `x/post-thread` | social | x-post-thread |
| `x/probe-timeline` | social | x-probe-timeline |
| `x/trends` | social | x-trends |
| `x/user-follow` | social | x-user-follow |
| `x/user-get` | social | x-user-get |
| `x/user-mentions` | social | x-user-mentions |
| `x/user-posts` | social | x-user-posts |
| `x/user-timeline` | social | x-user-timeline |
| `alibaba/happyhorse-1-0-i2v` | video | happyhorse-1-0-i2v |
| `alibaba/happyhorse-1-0-r2v` | video | happyhorse-1-0-r2v |
| `alibaba/happyhorse-1-0-t2v` | video | happyhorse-1-0-t2v |
| `alibaba/happyhorse-1-0-video-edit` | video | happyhorse-1-0-video-edit |
| `alibaba/happywan` | video | alibaba-happywan |
| `alibaba/wan-2-7-i2v` | video | wan-2-7-i2v |
| `alibaba/wan-2-7-r2v` | video | wan-2-7-r2v |
| `alibaba/wan-2-7-t2v` | video | wan-2-7-t2v |
| `alibaba/wan-2-7-videoedit` | video | wan-2-7-videoedit |
| `atmee/atmee-v2-video` | video | atmee-v2-video |
| `bfl/flux-3-video` | video | flux-3-video |
| `bria/video-eraser` | video | bria-video-eraser |
| `bria/video-green-screen` | video | bria-video-green-screen |
| `bria/video-increase-resolution` | video | bria-video-increase-resolution |
| `bria/video-replace-background` | video | bria-video-replace-background |
| `bria/video-rmbg` | video | bria-video-rmbg |
| `bytedance/omnihuman-1-0` | video | omnihuman-1-0 |
| `bytedance/omnihuman-1-5` | video | omnihuman-1-5 |
| `bytedance/seedance-1-0-pro` | video | seedance-1-0-pro |
| `bytedance/seedance-1-0-pro-fast` | video | seedance-1-0-pro-fast |
| `bytedance/seedance-1-5-pro` | video | seedance-1-5-pro |
| `bytedance/seedance-2-0` | video | seedance-2-0 |
| `bytedance/seedance-2-0-fast` | video | seedance-2-0-fast |
| `bytedance/seedance-2-0-mini` | video | seedance-2-0-mini |
| `bytedance/seedance-2-0-studio` | video | seedance-2-0-studio |
| `bytedance/seedance-2-0-studio-fast` | video | seedance-2-0-studio-fast |
| `bytedance/seedance-2-0-studio-mini` | video | seedance-2-0-studio-mini |
| `bytedance/seedance-2-5` | video | seedance-2-5 |
| `bytedance/seedance-2-5-flash` | video | seedance-2-5-flash |
| `bytedance/seedance-2-5-flash-studio` | video | seedance-2-5-flash-studio |
| `bytedance/seedance-2-5-studio` | video | seedance-2-5-studio |
| `bytedance/seedance-2-6` | video | seedance-2-6 |
| `bytedance/seedance-2-6-studio` | video | seedance-2-6-studio |
| `falai/fabric-1-0` | video | fabric-1-0 |
| `falai/flux-3-max` | video | flux-3-max |
| `falai/minimax-h3-max` | video | minimax-h3-max |
| `falai/minimax-h3-max-3d-to-video` | video | minimax-h3-max-3d-to-video |
| `falai/minimax-h3-max-camera-controls` | video | minimax-h3-max-camera-controls |
| `falai/minimax-h3-max-extend-video` | video | minimax-h3-max-extend-video |
| `falai/minimax-h3-max-insert-video` | video | minimax-h3-max-insert-video |
| `falai/minimax-h3-max-lip-sync` | video | minimax-h3-max-lip-sync |
| `falai/minimax-h3-max-recast` | video | minimax-h3-max-recast |
| `falai/minimax-h3-max-relight` | video | minimax-h3-max-relight |
| `falai/minimax-h3-max-styles` | video | minimax-h3-max-styles |
| `falai/minimax-h3-max-turbo` | video | minimax-h3-max-turbo |
| `falai/minimax-h3-max-turbo-extend-video` | video | minimax-h3-max-turbo-extend-video |
| `falai/wan-2-5` | video | wan-2-5 |
| `falai/wan-2-5-i2v` | video | wan-2-5-i2v |
| `google/gemini-omni-1-2-flash` | video | gemini-omni-1-2-flash |
| `google/veo-3-1` | video | veo-3-1 |
| `google/veo-3-1-fast` | video | veo-3-1-fast |
| `google/veo-3-1-lite` | video | veo-3-1-lite |
| `heygen/avatar-6` | video | heygen-avatar-6 |
| `heygen/avatar-video` | video | heygen-avatar-video |
| `heygen/create-avatar` | video | heygen-create-avatar |
| `heygen/lipsync` | video | heygen-lipsync |
| `heygen/photo-video` | video | heygen-photo-video |
| `heygen/video-agent` | video | heygen-video-agent |
| `heygen/video-translate` | video | heygen-video-translate |
| `klingai/avatar` | video | kling-avatar |
| `klingai/lip-sync` | video | kling-lip-sync |
| `klingai/video-o1` | video | kling-video-o1 |
| `klingai/video-v2-5` | video | kling-video-v2-5 |
| `klingai/video-v2-6` | video | kling-video-v2-6 |
| `klingai/video-v3` | video | kling-video-v3 |
| `klingai/video-v4` | video | kling-video-v4 |
| `klingai/video-v4-flash` | video | kling-video-v4-flash |
| `maku/extract-last-frame` | video | extract-last-frame |
| `maku/fast-wan` | video | fast-wan |
| `maku/html-to-video` | video | html-to-video |
| `maku/hyperframes-render` | video | hyperframes-render |
| `maku/latentsync-1-5` | video | latentsync-1-5 |
| `maku/latentsync-1-6` | video | latentsync-1-6 |
| `maku/ltx-video` | video | ltx-video |
| `maku/magi-1` | video | magi-1 |
| `maku/media-merger` | video | media-merger |
| `maku/remotion-render` | video | remotion-render |
| `maku/rife-video-interpolation` | video | rife-video-interpolation |
| `maku/videoseal` | video | videoseal |
| `maku/wan2gp-i2v` | video | wan2gp-i2v |
| `meta/muse-video-2` | video | muse-video-2 |
| `minimax/h3` | video | minimax-h3 |
| `mirage/avatar-x` | video | mirage-avatar-x |
| `mirage/text-overlays` | video | mirage-text-overlays |
| `mirage/video-1` | video | mirage-video-1 |
| `mirage/video-captions` | video | mirage-video-captions |
| `pika/pika-h3-flex` | video | pika-h3-flex |
| `pika/pika-h3-flex-oss` | video | pika-h3-flex-oss |
| `pika/pika-h3-flex-reference` | video | pika-h3-flex-reference |
| `pika/pika-h3-flex-upscale` | video | pika-h3-flex-upscale |
| `pixverse/avatar` | video | pixverse-avatar |
| `pixverse/c1` | video | pixverse-c1 |
| `pixverse/extend` | video | pixverse-extend |
| `pixverse/fusion` | video | pixverse-fusion |
| `pixverse/lip-sync` | video | pixverse-lip-sync |
| `pixverse/modify` | video | pixverse-modify |
| `pixverse/v6` | video | pixverse-v6 |
| `pruna/p-video` | video | p-video |
| `pruna/p-video-2` | video | p-video-2 |
| `pruna/p-video-2-pro` | video | p-video-2-pro |
| `pruna/p-video-2-pro-avatar` | video | p-video-2-pro-avatar |
| `pruna/p-video-2-pro-reference` | video | p-video-2-pro-reference |
| `pruna/p-video-animate` | video | p-video-animate |
| `pruna/p-video-avatar` | video | p-video-avatar |
| `pruna/p-video-edit` | video | p-video-edit |
| `pruna/p-video-replace` | video | p-video-replace |
| `pruna/p-video-upscale` | video | p-video-upscale |
| `pruna/vace` | video | vace |
| `pruna/wan-i2v` | video | wan-i2v |
| `pruna/wan-t2v` | video | wan-t2v |
| `runway/act-two` | video | runway-act-two |
| `runway/aleph-2` | video | aleph-2 |
| `runway/gen-4-5` | video | gen-4-5 |
| `runway/gen-4-turbo` | video | gen-4-turbo |
| `topaz/astra` | video | topaz-astra |
| `topaz/denoise` | video | topaz-denoise |
| `topaz/frame-interpolation` | video | topaz-frame-interpolation |
| `topaz/proteus` | video | topaz-proteus |
| `topaz/starlight` | video | topaz-starlight |
| `topaz/video-upscale` | video | topaz-video-upscale |
| `topaz/video-utilities` | video | topaz-video-utilities |
| `veed/subtitles` | video | veed-subtitles |
| `xai/grok-extend-video` | video | xai-grok-extend-video |
| `xai/grok-imagine-video` | video | xai-grok-imagine-video |
| `xai/grok-imagine-video-1-5` | video | grok-imagine-video-1-5 |
| `xai/grok-reference-video` | video | xai-grok-reference-video |
