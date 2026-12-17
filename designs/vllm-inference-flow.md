# vLLM Inference Flow

How a request moves through the vLLM-backed server (`src/strands_decider/vllm/`, gated by the `[vllm]` extra). Text-only; images are refused on this path.

Unlike the v2 inference flow (`inference-flow.md`), where we own the request loop end-to-end and call a `Backend` for the forward pass, here **vLLM owns the loop**. The whole subpackage is scaffolding around an unmodified `AsyncLLM`: we shape each decider request into the single `SamplingParams` shape vLLM accepts (`max_tokens=1`, neutral sampling, codes-only allowed tokens), feed it in, then read back one logprobs row per question. The only behavior we inject into vLLM's hot path lives in two plugin-registered pieces — an `EngineCore` monkey-patch (validation + state/question block-hash keys) and the `StrandsDecider` model with its prefix-bidir attention mask — both installed by `register()` behind the `STRANDS_DECIDER_VLLM_PLUGIN=1` opt-in gate. The diagram below shades the vLLM engine as the core box and draws the scaffolding around it; dashed arrows mark the two plugin hooks.

## Overview

```mermaid
flowchart LR
    client[Client]

    subgraph server[strands-decider serve-vllm]
        direction LR

        subgraph core[Core]
            direction TB
            req([Request])
            render[core.render<br/>→ state_ids + question_ids]
            read[core.read<br/>codes → answers + confidence]
            req -->|text| render
        end

        subgraph decider[Decider · scaffolding]
            direction TB
            shape[Shape into vLLM input<br/>SamplingParams per question<br/>max_tokens=1, codes only]
            q0[Ask question 0<br/>priming state blocks]
            qn[Ask questions 1..N<br/>concurrently]
            shape --> q0
            q0 -->|state cached| qn
        end

        subgraph vllm[vLLM core]
            direction TB
            sched[Continuous scheduler<br/>+ paged KV cache<br/>+ prefix caching]
            dec[[Gemma 4 decoder forward pass]]
            sched --> dec
        end

        subgraph plugin[strands-decider plugin hooks]
            direction TB
            engine[EngineCore patch<br/>validate request<br/>sha256 state / question<br/>block-hash extra keys]
            attn[PrefixBidirModelState<br/>split rows → bidir + causal<br/>FlashAttention / Triton × 2 per layer]
            head[Readout head<br/>readout.safetensors<br/>softcap · mask to code ids]
        end

        render -->|RenderedRequest| shape
        qn -->|AsyncLLM.generate| sched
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

The `vllm.general_plugins` entry point that points at `strands_decider.vllm:register` ships on the base distribution, so vLLM would otherwise auto-run `register()` for any process that has vLLM installed — even one that never touches strands-decider. `register()` is therefore gated on `STRANDS_DECIDER_VLLM_PLUGIN=1` and is a no-op otherwise. The `serve-vllm` Typer command and `python -m strands_decider.vllm` both set that var before importing vLLM; env vars inherit into vLLM's worker subprocesses, so the engine and every worker install the monkey-patches together. Callers using `strands_decider.vllm` as a library have to set the var themselves before importing `vllm`.

## 1. Routing

A request arrives at `POST /v1/systemone` (or `/invocations`). `server.py` reads the body under a 1 MiB cap and a 30 s timeout, then hands the bytes to `Decider.prepare`. Loopback is the default bind; a wider bind prints a warning because the server has no authentication of its own.

## 2. Text rendering (core)

`Decider._render` validates the JSON into a `core.Request` and calls `core.render` with the tokenizer and `max_length` the server loaded at startup. Output is a `RenderedRequest` holding one `RenderedQuestion` per question. Each question carries:

- `ids`: the full prompt token ids (state + question).
- `state_len` (= S): the boundary where the state ends and the question begins.
- `code_token_ids`: the answer codes valid for this question.

Images are refused at two gates: `_render` raises `RequestRefused(core.NO_VISION)` if the request carries any, and `engine._check` refuses `mm_features` inside vLLM too.

## 3. Hand-off to vLLM

`Decider.answer` fires one vLLM request per question through `AsyncLLM.generate`. `SamplingParams` is pinned to the only shape the plugin accepts:

- `max_tokens=1`, `detokenize=False`, `output_kind=FINAL_ONLY`.
- Neutral sampler (`temperature=1.0`, `top_p=1.0`, no penalties).
- `logprobs=len(code_token_ids)` and `allowed_token_ids=list(code_token_ids)` so vLLM returns processed logprobs over only the valid answer codes.
- `extra_args={PREFIX_END_KEY: state_len}` to carry S through to the engine and the attention state.

Question 0 is awaited to completion before questions 1..N fire together, so the state's paged blocks are already in the prefix cache when the concurrent batch starts.

## 4. EngineCore validation and cache keys

`engine.install()` monkey-patches `EngineCore.preprocess_add_request` so every strands-decider request runs through `_check` before vLLM sees it. `_check` refuses anything that could change a decision: non-integer or out-of-range S, non-neutral sampling, `logit_bias` / `bad_words` / `structured_outputs`, a `top_k` that could drop a code, missing allowed tokens with too few logprobs, and `mm_features`.

The same patch computes two hashes per request — `sha256(prompt[:S])` for the state and `sha256(state_digest || prompt[S:])` for the question — and stores them on `sampling_params`. A second patch on `kv_cache_utils.generate_block_hash_extra_keys` injects `("decider_state", state_digest)` into every block up to S and `("decider_question", question_digest)` into every block past S. Paged blocks are therefore keyed by the actual state and question content, not just raw token ids, so cross-request prefix sharing is still safe.

## 5. Scheduling and paged KV cache (vLLM)

vLLM's continuous scheduler batches these requests across clients. Each question runs as a single step because chunked prefill is refused, and the paged KV cache + prefix caching handle state reuse automatically: the first question for a given state populates the blocks; every subsequent question (same request or another client) reuses them.

`model._check_config` refuses every knob that could break this: chunked prefill, non-bf16 weights or KV cache, quantization, speculative decoding, KV connectors, pipeline or context parallelism, non-sha256 prefix hashing, FULL cudagraphs, and prompt embeds.

## 6. Decoder forward pass with the prefix_bidir split

`StrandsDeciderForConditionalGeneration` loads any checkpoint whose base architecture is `Gemma4ForConditionalGeneration` — shape is read from `hf_text_config` at load time, not hard-coded to E2B, so E2B, E4B, 26B-A4B, and 31B all work. Sliding windows are stripped (`_without_sliding_windows`), then it declares `PrefixBidirModelState` as its model state class. The 12B v2 checkpoint uses `Gemma4UnifiedForConditionalGeneration`, a distinct vLLM class not yet subclassed by this plugin; `settings.py` refuses it with a clear message, and the transformers backend is the current path for 12B.

For each step, `PrefixBidirModelState.prepare_attn` looks up each batch row's S, and `planning.plan_segments` splits the step's query rows into:

- `bidir` segments: state queries `[c, S)` attending to keys `[0, S)`, and question queries `[max(c, S), L)` attending to keys `[0, L)`. Both run non-causally.
- `causal` segments: any row without an S, or a row that only computes the final token (an exact cache-hit repeat whose mask is already causal).

The split is attached to every attention metadata object in the step. `_FlashImpl.forward` (on Hopper) and `_TritonImpl.forward` (on Ampere / Ada, or when `--attention-backend TRITON_ATTN` is set on Hopper) then run the backend's kernel twice per layer over the same paged KV cache — once non-causal with the bidir segments, once causal with the causal segments — slicing `query`/`output` by row indices and stitching results back. Both backends set `forward_includes_kv_cache_update = False`: keys and values are written in a separate op before attention reads them, so two reads on one cache are correct. The split logic is backend-agnostic; only the metadata dataclass and the kernel vLLM dispatches to differ. Any other backend (xFormers, FlashInfer, …) is refused at state init.

## 7. Readout (model, not core)

Unlike the transformers backend, the readout lives inside the vLLM model class. `_Decider.compute_logits` replaces the base LM head:

- Loads `readout.safetensors` as a separate bf16 linear.
- Projects the final hidden state, applies `tanh(z / c) · c` softcap, then divides by the trained `temperature`.
- Writes the result into a `-inf` vector of size `vocab_size` at the code positions.

vLLM then applies `allowed_token_ids` and returns processed logprobs for only those codes.

## 8. Decoding the answer (core)

`Decider._ask` reads `output.outputs[0].logprobs[0]` and exponentiates the logprob of each `code_token_ids` entry into a probability vector. `Decider.answer` gathers all per-question vectors and calls `core.read`, which runs the usual answer decoding and confidence calibration.

The response carries `answers`, `usage.input_tokens`, `usage.output_tokens`, `usage.cached_tokens` (summed from `num_cached_tokens` across all questions), and the server stamps `latency_ms` before returning.

## What's not here

- **Images.** Refused on this path; only the v2 server handles them.
- **Non-bf16, speculative decoding, pipeline / context parallelism.** All refused by `_check_config`. Tensor and data parallelism are not refused, just not exposed by the CLI yet (see #202). Shape is read from the checkpoint, so non-E2B `Gemma4ForConditionalGeneration` variants work on one GPU. FlashAttention (Hopper) and Triton attention (Ampere, Ada, or opt-in on Hopper) are both supported; other backends (xFormers, FlashInfer, …) are refused by `PrefixBidirModelState.__init__`.
- **12B.** The 12B v2 checkpoint uses `Gemma4UnifiedForConditionalGeneration` and is refused at startup; use the transformers backend for 12B until a Unified subclass lands.
- **31B at full 32 k context on a single 80 GB GPU.** Weights (~63 GB) leave ~4 GB for KV, which isn't enough for `max_model_len = 32769`. Pass `--max-length 8192` to serve 31B on one H100, or wait for multi-GPU tensor-parallel support for the full context.
- **Batching inside one request.** The decider fires one vLLM request per question; batching happens across requests in the scheduler, not inside `Decider.answer`.
