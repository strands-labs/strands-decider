# vLLM Inference Flow

How a request moves through the vLLM-backed server (`src/strands_decider/vllm/`, gated by the `[vllm]` extra). Text, and images when the checkpoint's `decision_config.inputs` lists `image`.

Unlike the v2 inference flow (`inference-flow.md`), where we own the request loop end-to-end and call a `Backend` for the forward pass, here **vLLM owns the loop**. The whole subpackage is scaffolding around an unmodified `AsyncLLM`: we shape each decider request into the single `SamplingParams` shape vLLM accepts (`max_tokens=1`, neutral sampling, codes-only allowed tokens), include pre-resized images under `multi_modal_data` when the prompt has any (which vLLM will embed in its vision tower and use to replace our `<|image|>` placeholders in our tokenized input), run a forward pass, then read back one logprobs row per question. The only behavior we inject into vLLM's hot path lives in two plugin-registered pieces — an `EngineCore` monkey-patch (validation + state/question block-hash keys, salted by image hashes) and the `StrandsDecider` model with its prefix-bidir attention mask — both installed by `register()` behind the `STRANDS_DECIDER_VLLM_PLUGIN=1` opt-in gate. The diagram below shades the vLLM engine as the core box and draws the scaffolding around it; dashed arrows mark the two plugin hooks.

## Overview

```mermaid
flowchart LR
    client[Client]

    subgraph server[strands-decider serve-vllm]
        direction LR

        subgraph core[Core]
            direction TB
            req([Request])
            render[core.render<br/>→ state_ids + question_ids<br/>+ image placeholders]
            pix[backends.images.image_pixels<br/>decode · EXIF · resize to target]
            read[core.read<br/>codes → answers + confidence]
            req -->|text| render
            req -->|images| pix
        end

        subgraph decider[Decider · scaffolding]
            direction TB
            shape[Shape into vLLM input<br/>SamplingParams per question<br/>max_tokens=1, codes only<br/>+ multi_modal_data when images]
            q0[Ask question 0<br/>priming state blocks]
            qn[Ask questions 1..N<br/>concurrently]
            shape --> q0
            q0 -->|state cached| qn
        end

        subgraph vllm[vLLM core]
            direction TB
            mm[Gemma4 multimodal processor<br/>do_resize=False]
            sched[Continuous scheduler<br/>+ paged KV cache<br/>+ prefix caching]
            dec[[Gemma 4 decoder forward pass<br/>vision tower + projector + text]]
            mm --> sched
            sched --> dec
        end

        subgraph plugin[strands-decider plugin hooks]
            direction TB
            engine[EngineCore patch<br/>validate request<br/>sha256 state / question<br/>+ mm_hash salt on state<br/>block-hash extra keys]
            attn[PrefixBidirModelState<br/>split rows → bidir + causal<br/>FlashAttention / Triton × 2 per layer]
            head[Readout head<br/>readout.safetensors<br/>softcap · mask to code ids]
        end

        render -->|RenderedRequest| shape
        pix -->|PIL images| shape
        qn -->|AsyncLLM.generate| mm
        dec -->|logprobs on codes| qn
        qn -->|probabilities + cached tokens| read

        sched -.->|patched by| engine
        dec -.->|uses| attn
        dec -.->|uses| head
    end

    client -->|POST /v1/systemone| req
    read -->|response + latency_ms + usage| client
```

## 0. Plugin opt-in

We gate vLLM plugin registration behind `STRANDS_DECIDER_VLLM_PLUGIN=1` so `register()` is a no-op for any process that has vLLM installed but doesn't want our patches. `strands-decider serve-vllm` and `python -m strands_decider.vllm` set it for you before importing vLLM — the env var inherits into every worker subprocess, so the engine and workers install the two plugin hooks (the `EngineCore` validation patch and the prefix-bidir model state) together. Library callers using `strands_decider.vllm` directly have to set the var themselves before importing `vllm`.

## 1. Routing

A request arrives at `POST /v1/systemone` (or `/invocations`). `server.py` reads the body, handles timeout and validation, then hands the bytes to `Decider.prepare`.

## 2. Rendering (core)

`Decider._render` validates the JSON into a `core.Request` and calls `core.render` with the tokenizer and `max_length` the server loaded at startup. Output is a `RenderedRequest` holding one `RenderedQuestion` per question. Each question carries:

- `ids`: the full prompt token ids (state + question).
- `state_len` (= S): the boundary where the state ends and the question begins.
- `code_token_ids`: the answer codes valid for this question — one code per `choice` option, two for a `noul` (yes/no), or one per bin for a `score`.
- `images`: each `RenderedImage` with its `<|image|>` placeholder span in `state_ids[start:end]`. Images render into the state part, so they fall inside the bidir prefix.

At startup, `settings.py` checks whether the checkpoint's `decision_config` lists `image`. If it does, it checks the checkpoint's `processor_config.json` against the core's placeholder arithmetic, and a mismatch stops the server before it starts. If it doesn't, the server refuses image requests with a 422. The per-request image cap defaults to 4 and is set with `--max-images`.

When images are accepted, `Decider.answer` runs `backends.images.image_pixels` in a thread to decode each image (base64 → PIL → EXIF orient → RGB) and resize to the target size using core's own `resize_image`. The same resized pixels are reused for every question.

## 3. Hand-off to vLLM

`Decider.answer` fires one vLLM request per question through `AsyncLLM.generate`. `SamplingParams` is pinned to the only shape the plugin accepts:

- `max_tokens=1`, `detokenize=False`, `output_kind=FINAL_ONLY`.
- Neutral sampler (`temperature=1.0`, `top_p=1.0`, no penalties).
- `logprobs=len(code_token_ids)` and `allowed_token_ids=list(code_token_ids)` so vLLM returns processed logprobs over only the valid answer codes.
- `extra_args={PREFIX_END_KEY: state_len}` to carry S through to the engine and the attention state.

When the request carries images, the prompt dict becomes `{"prompt_token_ids": [...], "multi_modal_data": {"image": [PIL, ...]}, "mm_processor_kwargs": {"do_resize": False}}`. The pre-resized pixels match what the transformers backend builds, and `do_resize=False` tells Gemma 4's multimodal processor to pass them through unchanged. The same PIL list is attached to every question in the request (they share the state), so vLLM's prefix cache can still hit on the shared state blocks.

Question 0 is awaited to completion before questions 1..N fire together, so the state's paged blocks are already in the prefix cache when the concurrent batch starts.

## 4. Cache keys

Each incoming decider request fans out to N separate `AsyncLLM.generate` calls — one per question, all sharing the same state (and images). vLLM sees them as N independent requests; to reuse the state's KV cache across the N questions, their paged blocks have to resolve to the same hash key.

This step changes how vLLM keys those blocks. Our `engine.install()` patch computes two sha256 digests per request. The state digest covers the state's token ids, with each image's `mm_hash` (vLLM's own hash of the image) mixed in, because two images share the same `<|image|>` token ids. The question digest covers the question's token ids and is chained to the state digest. The state digest goes into the first block's hash, and the question digest into each block that reaches past S. The blocks in between are covered too, because vLLM chains each block's hash to the one before it.

Effect: every question of the same request produces an identical state digest, so their state blocks collide on the hash and vLLM returns a cache hit — the vision tower runs once, the state K/V is computed once, and questions 1..N just prefill their own tails. (As a free bonus, two separate incoming requests that happen to share the same state + same images also share cache blocks; two that share text but differ in images do not false-share, because the salt keeps the digests distinct.)

## 5. Decoder forward pass with the prefix_bidir split

`StrandsDeciderForConditionalGeneration` subclasses Gemma 4's vLLM model with a few swaps: it opts into Gemma's image processor (so vLLM can turn image inputs into vision-tower inputs), loads the vision + projector weights alongside text, and strips Gemma's sliding-window attention so attention is full over the whole sequence. 12B uses a different Gemma class we haven't subclassed, so `settings.py` refuses it at startup; use the transformers backend for 12B.

The model installs a custom attention plan ("prefix-bidir split"). Normal decoders attend causally: each position sees only the ones before it. This model was trained differently: state and image rows see the whole state, and question rows see the whole prompt, both in both directions. So each step splits its rows into `bidir` rows (any prompt with a state boundary S) and `causal` rows (a row without S, or a cached repeat that only computes the last token). The attention kernel then runs twice per layer, once non-causally over the bidir rows and once causally over the rest, and the results are stitched back together.

## 6. Readout (model, not core)

A normal LLM has an LM head — a learned linear that maps the final hidden state to a distribution over the whole vocabulary. We don't use it; we trained our own small head on just the answer codes.

We hook vLLM's `compute_logits` to run that head: load `readout.safetensors` (bf16 linear), project the final hidden state, apply a `tanh`-based softcap and the trained temperature, and write the scores into a `-inf`-filled vocab-sized vector at only the code positions. vLLM then returns logprobs for just those codes.

Why "model, not core": the transformers backend runs this same readout in our own Python code (`strands_decider/core`). vLLM only lets us hook the LM head via the model class, so for the vLLM path the readout sits inside the model.

## 7. Decoding the answer (core)

`Decider._ask` reads `output.outputs[0].logprobs[0]` and exponentiates the logprob of each `code_token_ids` entry into a probability vector. `Decider.answer` gathers all per-question vectors and calls `core.read`, which runs the usual answer decoding and confidence calibration.

The response carries `answers`, `usage.input_tokens`, `usage.output_tokens`, `usage.cached_tokens` (summed from `num_cached_tokens` across all questions), and the server stamps `latency_ms` before returning.

## What the plugin refuses

Anything that could change a decision is refused, never silently adjusted.

- **Per request** (`engine._check`, run by the `EngineCore` patch): an S that isn't an integer with 1 ≤ S < L, `max_tokens` other than 1, non-neutral sampling, a `top_k` that could drop a code, `logit_bias` / `bad_words` / `structured_outputs`, and no `allowed_token_ids` with fewer logprobs than codes.
- **At startup** (`model._check_config`): chunked prefill, `--max-num-scheduled-tokens` below `--max-model-len`, micro-batching under data parallelism, FULL cudagraphs, unprocessed logprobs, non-bf16 weights or KV cache, quantization, prompt embeds, prefix hashing other than sha256, speculative decoding, KV connectors, KV fast prefill, and pipeline or context parallelism.

## What's not here

- **Non-bf16, speculative decoding, pipeline / context parallelism.** Refused at startup ([What the plugin refuses](#what-the-plugin-refuses)). Tensor and data parallelism are supported, through `--tensor-parallel-size` and `--data-parallel-size`. Shape is read from the checkpoint, so non-E2B `Gemma4ForConditionalGeneration` variants work on one GPU. FlashAttention (Hopper) and Triton attention (Ampere, Ada, or opt-in on Hopper) are both supported; other backends (xFormers, FlashInfer, …) are refused by `PrefixBidirModelState.__init__`.
- **Images through `vllm serve`.** Images are only supported through `strands-decider serve-vllm`, where the Decider builds every prompt and a client can't name an image. Through `vllm serve` with the plugin loaded, a client can attach a `uuid` to an image, and vLLM then hashes the uuid in place of the pixels. Two requests with different images and the same uuid would get the same state key, so the second could be answered from the first one's cache.
- **Checkpoints from `training.quantize`.** vLLM would load the original weights beside `quant/` and read the temperature fitted for the quantized ones, so `settings.py` and the model class refuse a checkpoint with that folder. `strands-decider serve` reads it.
- **12B.** The 12B v2 checkpoint uses `Gemma4UnifiedForConditionalGeneration` and is refused at startup; use the transformers backend for 12B until a Unified subclass lands.
- **31B at full 32 k context on a single 80 GB GPU.** Weights (~63 GB) leave ~4 GB for KV, which isn't enough for `max_model_len = 32769`. Pass `--max-length 8192` to serve 31B on one H100, or `--tensor-parallel-size 2` on a multi-GPU host for the full context.
- **Batching inside one request.** The decider fires one vLLM request per question; batching happens across requests in the scheduler, not inside `Decider.answer`.
