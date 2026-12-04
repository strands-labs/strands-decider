# strands-decider-vllm

A small vLLM 0.34 plugin for **text-only Strands Decider V2 E2B** checkpoints. It keeps vLLM's continuous scheduler, replaces the LM head with the trained readout, applies the `prefix_bidir` attention mask, and keys cached blocks by the state and question they depend on.

This first change intentionally does not serve images, other V2 layouts, tensor parallelism, or other vLLM versions.

## Install

Python 3.11 or later, vLLM 0.34.x, and an H100-class GPU:

```bash
pip install './vllm-plugin'
```

The plugin refuses non-FlashAttention backends. Ampere and Ada support needs a separate Triton-attention implementation.

## Serve

```bash
CUDA_VISIBLE_DEVICES=0 strands-decider-vllm serve /path/to/checkpoint --port 8000
```

The server exposes `POST /v1/systemone`, `POST /invocations`, `GET /health`, and `GET /ping`. Requests use the normal text System One schema. Images get HTTP 422.

Useful flags:

| Flag | Default |
| --- | --- |
| `--host`, `--port` | `127.0.0.1`, `8000` |
| `--served-model-name` | `strands-decider` |
| `--max-length` | checkpoint's validated length |
| `--max-num-batched-tokens` | `--max-length + 1` |
| `--max-num-seqs` | vLLM default |
| `--gpu-memory-utilization` | `0.90` |
| `--limit-concurrency` | `128` |

The server has no authentication and defaults to loopback. For remote access, use an SSH port forward or put SageMaker IAM or an authenticating proxy in front of it. The request body is capped at 1 MiB. A wider bind prints a warning.

## Correctness gates

The plugin refuses settings or requests that could change a decision: chunked prefill, non-bf16 weights or KV cache, quantization, speculative decoding, unsupported parallelism, prompt embeddings, unsafe cache hashing, sampling, missing or invalid state boundaries, and images.

Each question is one vLLM request. The first question completes before the rest start so later questions can reuse the state's cached blocks. Responses include `latency_ms` and `usage.cached_tokens`.

## Limits

- E2B's `Gemma4ForConditionalGeneration` layout only.
- Text only.
- One GPU.
- vLLM 0.34.x only.
- FlashAttention only; Triton attention is a follow-up.
- A prompt is computed in one step, so chunked prefill is off.

## Tests

```bash
pip install . './vllm-plugin[test]'
pytest -q vllm-plugin/tests
```

CI runs the CPU unit tests against the pinned vLLM 0.34 CPU wheel. An H100 smoke test with a real E2B checkpoint is a release gate and its command and results belong on the pull request.
