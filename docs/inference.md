# Inference server

Strands Decider ships with a small HTTP server so your applications can keep
one model loaded and ask it many questions over the network. The server runs
the same engine as the CLI, so the answers match `strands-decider ask`.

## Install and serve

```bash
pip install strands-decider
strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v1-2610 --port 8000
```

On first start the engine downloads the checkpoint and warms every request
shape so later requests do not pay a one-time compile cost.

To serve offline (`HF_HUB_OFFLINE=1`), download the whole repository first with
`hf download <repo>`. That also keeps the repository's file list, which the
server checks a downloaded v2 model against before it loads it, both in the Hub
cache and in a `--local-dir` directory. A model downloaded one file at a time, or
by huggingface_hub 1.21 or earlier, has no such list, and the server refuses it:
run the `hf download` command in the error once, with network access.

Download each revision into its own directory. `hf download --local-dir` keeps
the files that the directory already has and the new revision does not, so a
quantized checkpoint's `quant/` folder can stay beside another revision's weights
and temperature. The server refuses such a directory.

## HTTP API

The server exposes three endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/systemone` | Ask one or more questions about a shared state. |
| `GET` | `/health` | Liveness, plus device and vision flags. |
| `GET` | `/ping` | Readiness without touching the engine. |

A request picks a question type for each question. The server encodes the
shared state once and evaluates every question against that encoding:

```bash
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Refund request from customer in EU for a damaged item.",
  "questions": {
    "queue":  {"type": "choice", "instructions": "Which queue handles this?",
               "criteria": {"refunds": "refund request", "returns": "return request",
                            "complaints": "complaint", "general": "other"}},
    "urgent": {"type": "noul",   "instructions": "Is this time-sensitive?"},
    "sev":    {"type": "score",  "instructions": "How severe is the complaint?",
               "criteria": ["minor", "moderate", "major"]}
  }
}'
```

The response names the selected option for each `choice`, the probability for
each `noul`, and the expected level with its distribution for each `score`.
Every answer includes a calibrated confidence.

## Devices

The server picks a device automatically — `cuda`, then `mps`, then `cpu`. Pass
`--device` to override. On Apple silicon, `--device mlx` runs the torso on
Metal through mlx-lm.

| Flag | Install | Target |
| --- | --- | --- |
| `--device cuda` | `pip install "strands-decider[cuda]"` | NVIDIA GPU on Linux or WSL2. |
| `--device mps` | `pip install strands-decider` | Apple silicon GPU. |
| `--device mlx` | `pip install "strands-decider[mlx]"` | Apple silicon GPU through mlx-lm. |
| `--device cpu` | `pip install strands-decider` | CPU-only hosts. |

## Flags worth knowing

- `--vision` loads the vision tower on the v1 Qwen3.5 checkpoint so requests
  may carry base64 `images`. v2 Gemma 4 models accept images without this
  flag. See [designs/images](../designs/images.md).
- `--max-concurrency N` caps in-flight requests. With v1 batching it bounds
  how many requests can wait for or use the micro-batcher; v2 checkpoints
  bound concurrent backend calls and return 503 after `--queue-timeout`.
- `--max-batch N` sets both the per-request question budget and the v1
  cross-request row budget.
- `--batching` and `--no-batching` control v1 cross-request batching. It is
  on by default for v1 CUDA checkpoints and off for other devices and v2.
- `--batch-wait-ms N` lets a v1 request wait up to N milliseconds for other
  queued requests. The default, 0, takes only requests already queued.
- `--no-batch-tune` skips the v1 CUDA startup profiling run.
- `--device-map auto` splits a model across multiple GPUs when one is not
  enough.
- `--quantization 4bit` or `8bit` loads a v2 model's linear layers in 4 or 8
  bits with bitsandbytes, on `--device cuda`
  (`pip install "strands-decider[quantization]"`). The weights take about a
  third or a half of the bfloat16 memory, and the probabilities change a
  little. It saves memory, not time: a request takes about 1.2 times as long
  as in bfloat16 in 4 bits, and about 2.2 times in 8 bits. Measurements are in
  [issue 172](https://github.com/strands-agents/strands-decider/issues/172).
- `--host-embeddings` keeps the per-layer embedding table of a v2 E2B or E4B
  model in host memory, on `--device cuda`. The table is only looked up by
  token, so the answers are the same, and E4B needs 5.25 GiB less GPU memory.
  It does not combine with `--device-map` or `--quantization`; it does with a
  checkpoint from `training.quantize`
  ([measurements](../evaluation/quantization.md#memory-below-8-gib)).

## Shared-prefix cache

Asking several questions about the same state is nearly free because the
server encodes the state once and reuses the hidden representation for every
question in the request. For low-latency decisions, pack related questions
into a single POST rather than opening several.

## Cross-request batching

On CUDA, v1 text checkpoints batch rows from concurrent requests into shared,
right-padded forwards. One worker owns the device. Each forward stays within
`--max-batch` rows and `--max-batch-tokens` padded tokens, or 16,384 tokens
when the token cap is unset. Requests with several questions still use the
shared-prefix path alone.

At startup, v1 CUDA serving profiles 1, 2, 4, and larger row counts at 256,
1,024, and 4,096 tokens. It stops when a forward runs out of memory and keeps
the fastest row count for each width. `--no-batch-tune` skips the profiling
run. `/health` reports the budgets, tuned caps, cycles, requests, and largest
number of requests in one cycle.

On one L40S, the v1 `strands-decider-2B-qwen3.5-v1-2610` checkpoint with 32
requests in flight served 49.1 decisions/s at 256 tokens, versus 6.4 without
batching. It served 7.77 versus 3.03 at 1,024 tokens and 3.20 versus 1.07 at
4,096 tokens. Tuned and unbatched serving selected the same answer on 99.58%
of 1,895 decision prompts; the differences were near ties. Batching can reduce
throughput when one request already fills the GPU, so use `--no-batching` for
that workload.

The v2 `DecisionEngine` keeps its existing bounded-concurrency path and does
not use this v1 row batcher. Passing `--batching`, `--batch-tune`, or a nonzero
`--batch-wait-ms` for a v2 checkpoint fails before the listener starts instead
of silently ignoring the setting.

## vLLM serving path

On Linux + NVIDIA, the `[vllm]` extra installs a second entry point,
`strands-decider serve-vllm`, that runs the same checkpoint on stock
vLLM 0.36 instead of the default `DecisionEngine` / transformers backend.
The HTTP API is identical — same `POST /v1/systemone`, same response
shape — so clients do not change, except for the image cap under
`--max-images`.

```bash
pip install "strands-decider[vllm]"
strands-decider serve-vllm StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8000
```

What this path gives you over the default server:

- Paged KV cache with cross-request prefix caching keyed on the state
  digest, so the shared prefix is reused across unrelated requests, not
  just across questions inside one request.
- vLLM's continuous scheduler, so throughput under concurrent load is
  bounded by the scheduler rather than a single worker.
- Same answer and confidence as the transformers backend — the readout
  head and prefix-bidirectional attention mask are installed in vLLM by
  a plugin (gated by `STRANDS_DECIDER_VLLM_PLUGIN=1`, which the CLI sets
  for you).

Images are only supported through `serve-vllm`, not through `vllm serve`
with the plugin loaded.

### Flags worth knowing

The vLLM path has its own flag surface; it does not share `--device`,
`--batching`, `--quantization`, or the v1 batcher flags with the default
`serve`.

- `--revision REV` pins the checkpoint revision.
- `--host`, `--port` set the bind address (loopback by default — a wider
  bind prints a warning because the server has no authentication).
- `--served-model-name NAME` names the model in responses and logs.
- `--max-length N` caps the input tokens the server will accept
  (`state` + each `questions[*].instructions` tokenized). vLLM
  pre-allocates its KV cache sized for `N + 1`, so lowering it is the
  main way to fit a bigger model on a smaller GPU. Defaults to the
  checkpoint's `decision_config.max_length_validated`. For 31B on one
  80 GB H100, pass `--max-length 8192`.
- `--max-num-batched-tokens N` caps tokens per scheduler step. Must be
  `>= --max-length + 1`; defaults to `--max-length + 1`.
- `--max-num-seqs N` caps the number of sequences vLLM schedules
  concurrently. Smaller values trade throughput for lower per-request
  tail latency.
- `--gpu-memory-utilization FRAC` is the fraction of each GPU's HBM
  vLLM claims for weights, activations, and KV cache (default `0.90`).
  Raise toward `0.95` if you need a few more GB of KV on a tight model;
  don't go to `1.0` without headroom for activation spikes.
- `--tensor-parallel-size N` shards one model replica across `N` GPUs
  (default `1`). Use it when weights + KV cache do not fit on one
  device, or when you need more KV headroom for full context. Scales
  best within a node (NVLink). Pipeline parallelism stays refused.
- `--data-parallel-size N` runs `N` independent replicas in parallel
  for throughput (default `1`). `--tensor-parallel-size × --data-parallel-size`
  must not exceed the GPUs vLLM sees. For 31B at full 32 k context on
  a p5.48xlarge, pass `--tensor-parallel-size 2`.
- `--limit-concurrency N` caps in-flight HTTP requests at the FastAPI
  layer (default 128). Returns 503 once the ceiling is hit.
- `--max-images N` caps images per request (default 4). `serve` has no
  cap, so a request that `serve` answers gets a 422 here when it has more
  than N images; raise `--max-images` to match. The cap also sets the
  request-body limit (about 22 MiB per image). Ignored when the
  checkpoint's `decision_config.inputs` does not list `image`; those
  checkpoints refuse image requests with HTTP 422.

What is not a flag yet:

- No `--device` — vLLM picks the one CUDA device it sees.
- No checkpoint from `training.quantize` (one with a `quant/` folder): it is
  refused at startup. Serve it with `strands-decider serve`.

### GPUs

vLLM picks FlashAttention on Hopper (H100, H200) and Triton attention on
Ampere (A10G) and Ada (L40S). Both backends go through the same
prefix-bidirectional split, so the server returns the same answers on
either. Pass `--attention-backend TRITON_ATTN` to force Triton on Hopper.
Other backends (xFormers, FlashInfer, …) are refused at startup.

Tested combinations so far:

- **H100:** E2B, E4B, 26B-A4B, 31B (with `--max-length 8192`, or at
  full 32 k context with `--tensor-parallel-size 2` on a multi-GPU host).
- **L40S (48 GB):** E2B, E4B.
- **A10G (24 GB):** E2B. E4B does not fit at the default
  `--max-length`; lower it to serve E4B on 24 GB.

See [designs/vllm-inference-flow](../designs/vllm-inference-flow.md) for
how a request moves through the plugin, how the EngineCore patch makes
prefix-bidirectional attention safe for prefix caching, and
[what the plugin refuses](../designs/vllm-inference-flow.md#what-the-plugin-refuses).

## Deeper reading

- [designs/inference](../designs/inference.md) — full operator reference,
  calibration notes, and Mac/MLX kernel details.
- [designs/vllm-inference-flow](../designs/vllm-inference-flow.md) —
  vLLM path: plugin opt-in, request shaping, EngineCore patch, readout.
- [Deployment](deployment/local.md) — local, SageMaker, Lambda, and other hosting targets.
