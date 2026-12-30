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

## HTTP API

The server exposes three endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/systemone` | Ask one or more questions about a shared state. |
| `GET` | `/health` | Liveness, plus device and vision flags. |
| `GET` | `/ping` | Readiness without touching the engine. |

With `--device neuron`, `/health` and `/ping` answer `503` with
`{"status": "closed"}` once the backend has shut down, for example because one
of its worker processes failed alone. The server's log says why. Restart the
server to serve again.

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
Metal through mlx-lm. `--device neuron` runs on AWS Trainium2 and is never
picked automatically.

| Flag | Install | Target |
| --- | --- | --- |
| `--device cuda` | `pip install "strands-decider[cuda]"` | NVIDIA GPU on Linux or WSL2. |
| `--device mps` | `pip install strands-decider` | Apple silicon GPU. |
| `--device mlx` | `pip install "strands-decider[mlx]"` | Apple silicon GPU through mlx-lm. |
| `--device cpu` | `pip install strands-decider` | CPU-only hosts. |
| `--device neuron` | Inside the Neuron container, see [below](#aws-trainium2---device-neuron) | AWS Trainium2 through TorchNeuron. |

### AWS Trainium2 (`--device neuron`)

The Neuron backend splits a v2 model checkpoint's text decoder over several
NeuronCores by tensor parallelism, one worker process per core. It is text
only (a request with images gets 422), runs bfloat16, always encodes the state
once per pass, and serves prompts up to the checkpoint's validated length
(32,768 tokens for the v2 models). A mixture-of-experts checkpoint (26B-A4B)
also splits its experts over the cores, and uses all 64 NeuronCores of a
`trn2.48xlarge` by default: each core runs its experts on every token, so more
cores do less each. The checkpoints it has been checked on are listed with
their measurements under [Checked checkpoints](#checked-checkpoints).

**Requirements.** A Trainium2 instance (tested on `trn2.48xlarge`), and the
Neuron deep learning container with PyTorch 2.14 and TorchNeuron from Neuron
SDK 2.34.0
(`public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04`),
which carries the Neuron Runtime 2.36 that its compiled graphs need.

**Getting a Trainium2 instance.** The AWS Neuron documentation covers each way
to get one ([Deploy on AWS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/index.html)):

- **Amazon EC2:** launch a trn2 instance, for example from a
  [Neuron Deep Learning AMI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/environments/dlami.html),
  which has the Neuron driver, and run the Neuron PyTorch container on it
  ([PyTorch DLC setup](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/setup/pytorch/dlc.html)).
- **Amazon EKS:** add trn2 nodes and install the Neuron device plugin
  ([Kubernetes getting started](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/eks/setup.html)).
- **Amazon SageMaker:** see
  [Neuron on SageMaker](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/sagemaker/index.html),
  and check that the SageMaker feature you use offers trn2 instances.

Use the container's `torch` and `torch-neuronx`: a `pip install` that replaces
them breaks the backend. Install into a virtual environment that sees the
container's packages, with the Neuron stack pinned:

```bash
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip list | awk '$1 ~ /^(torch|torch-neuronx|neuronx-cc|nki|numpy)$/ {print $1"=="$2}' > neuron.txt
pip install -c neuron.txt "strands-decider[neuron]"
strands-decider serve "$CHECKPOINT" --device neuron --port 8000   # a checked checkpoint
```

`torchvision` is a dependency only for the 12B's image processor. If pip can't
find a `torchvision` that matches the container's `torch`, install
strands-decider with `--no-deps` and its other dependencies under the same
constraints file. The Neuron backend doesn't need `torchvision`. The SDK 2.34
container ships none; to add the CPU build that matches its `torch` without
touching `torch`, use `pip install --no-deps --index-url
https://download.pytorch.org/whl/cpu torchvision==0.29.0+cpu`.

**Start-up.** Each worker loads only its slice of the weights, then compiles
the graphs for the common request shapes, or loads them from the compile cache.
With the cache warm, start-up is the weight load and a cache read per shape. A request whose
shape bucket hasn't been compiled yet pays that compile once, from about 40
seconds for a short prompt to several minutes at 32K tokens. Keep the cache on
persistent storage with TorchNeuron's `TORCH_NEURONX_NEFF_CACHE_DIR` and
`TORCH_NEURONX_HLO_CACHE_DIR`. Put `TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR` on a
local disk.

#### Checked checkpoints

Each was measured on a `trn2.48xlarge` at LNC=2, in bfloat16, with Neuron SDK
2.33.1, against its own references with `tools/parity.py`. Conformance means at
least 1,000 questions, top-1 agreement of at least 0.98 and a mean absolute
probability difference of at most 0.02 (`tests/core_conformance.py`). Each
checkpoint's conformance was checked again on Neuron SDK 2.34.0, at the layout
given for it under "Several copies per instance" below, and holds within the
same bounds.

| Checkpoint | NeuronCores | Typed Decisions request, p50 | One question at 4K / 32K tokens | Conformance |
| --- | --- | --- | --- | --- |
| `StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611` | 64 | 33.4 ms (about 1K tokens, five questions) | 114 ms / 1.17 s | Golden vectors up to 32K tokens: 1,227 questions, top-1 0.991, mean \|dp\| 0.009. Typed Decisions against a float32 CPU run of the transformers backend (the checkpoint publishes no predictions): 2,000 decisions, top-1 0.986, mean \|dp\| 0.012, accuracy 0.754 (CPU run 0.757). JevBench: 214 of 231 (92.6; published 92.6). |

**Several copies per instance.** For throughput rather than single-request
latency, run several servers on one instance, each on its own NeuronCores
(`STRANDS_NEURON_TP` and `STRANDS_NEURON_CORES`) and port. Pin each one to the
vCPUs of its cores' NUMA node, and set `STRANDS_NEURON_THREADS=1`.
`tools/neuron/serve_copies.sh` starts them this way (`tools/neuron/cpusets.py`
picks the vCPUs), each with its own collectives root port on 127.0.0.1, and
`tools/neuron/throughput.py` measures them together with one closed-loop client
per copy. More, smaller copies usually do more work per instance, even though
each request takes longer. Let one server compile a layout's shapes before
starting the others: copies compiling at once share the host's CPUs.

The 26B-A4B was measured on a `trn2.48xlarge` with the 231 JevBench requests,
one in flight per copy (the last two rows with Neuron SDK 2.34.0, the others
with 2.33.1):

| Copies x NeuronCores | Routed experts | One question: requests per second, p50 / p95 | 30 questions about one state: requests per second, p50 / p95 |
| --- | --- | --- | --- |
| 1 x 64 | off | about 26, 38 / 96 ms | about 8.8, 114 / 416 ms |
| 8 x 8 | off | 104, 34 / 260 ms | 17.1, 355 / 1,160 ms |
| 16 x 4 | off | 114, 49 / 478 ms | 18.7, 661 / 1,877 ms |
| 8 x 8 | `STRANDS_NEURON_MOE_ROUTED=2048` | 133, 34 / 160 ms | 28.4, 202 / 780 ms |
| 16 x 4 | `STRANDS_NEURON_MOE_ROUTED=2048` | 169, 50 / 243 ms | 36.5, 316 / 979 ms |
| 8 x 8 | `STRANDS_NEURON_MOE_ROUTED=2048`, `STRANDS_NEURON_BUCKETS=fine` | 138, 31 / 159 ms | 27.9, 203 / 749 ms |
| 16 x 4 | `STRANDS_NEURON_MOE_ROUTED=2048`, `STRANDS_NEURON_BUCKETS=fine` | 172, 48 / 247 ms | 37.8, 321 / 945 ms |

Without routed experts, each NeuronCore runs its share of the experts on every token, and with
30 questions per request (2,700-6,400 tokens) that compute bounds the instance at 17-19
requests per second. With `STRANDS_NEURON_MOE_ROUTED`, each expert runs on its routed tokens
only. Compiling its graphs for the 30-question buckets takes about 40 minutes the first time;
later servers reuse them from the compile cache (keep `NKI_ENABLE_TRACE_CACHE` at its default,
`1`). For many-question traffic, 8 x 8 with routed experts and fine buckets keeps the median
30-question request near 200 ms; 16 x 4 serves the most requests per instance, at about 320 ms.
`STRANDS_NEURON_BUCKETS=fine` adds about 11 compiled graphs for this traffic.

With the routed-experts kernel's static first chunk, three layers per graph,
the host BLAS cap and LNC=1, on Neuron SDK 2.34.0 (DLAMI torch-neuronx venv,
Python 3.12), one closed-loop client per copy. Each row names the change in this
branch's history that carries the code it was measured with (by commit subject, since
hashes change when the branch is rebased): "one BLAS thread" is "perf(neuron): one BLAS
thread for the host's readout"; "LNC=1 docs" is "docs(neuron): how to run at LNC=1, and
the 26B-A4B's throughput per commit" (with the routed-experts crossover at 768 / 512).
The rows were measured before this branch was rebased, at commits with the same changes.
Each was run with `STRANDS_NEURON_BUCKETS=fine
STRANDS_NEURON_THREADS=1 CKPT=<checkpoint> REQUESTS=<JevBench requests>
OUT=<dir> tools/neuron/tput_run.sh` and the variables shown:

| Copies x NeuronCores | Change | Variables | One question: requests per second, p50 / p95 | 30 questions: requests per second, p50 / p95 |
| --- | --- | --- | --- | --- |
| 16 x 4 | one BLAS thread | `CORES=4 COPIES=16 STRANDS_NEURON_MOE_ROUTED=2048` | 173, 47 / 246 ms | 37.7, 319 / 941 ms |
| 16 x 4 | LNC=1 docs | `CORES=4 COPIES=16 STRANDS_NEURON_MOE_ROUTED=768` | 177, 49 / 241 ms | 40.6, 301 / 944 ms |
| 8 x 8 | LNC=1 docs | `CORES=8 COPIES=8 STRANDS_NEURON_MOE_ROUTED=768` | 136, 32 / 162 ms | 28.3, 206 / 757 ms |
| 16 x 8, LNC=1 | one BLAS thread | `NEURON_LOGICAL_NC_CONFIG=1 CORES=8 COPIES=16 STRANDS_NEURON_MOE_ROUTED=2048` | 173, 46 / 222 ms | 37.9, 283 / 793 ms |
| 16 x 8, LNC=1 | LNC=1 docs | `NEURON_LOGICAL_NC_CONFIG=1 CORES=8 COPIES=16 STRANDS_NEURON_MOE_ROUTED=512` | 198, 47 / 217 ms | 46.2, 285 / 787 ms |

Without the BLAS cap (`STRANDS_NEURON_HOST_BLAS_THREADS=0`), 16 x 4 at the BLAS-cap commit
serves 146 one-question requests per second: numpy's BLAS pool spins a thread
per vCPU in every copy.

**LNC=1.** A trn2 NeuronCore is two physical cores run as one logical core
(LNC=2, the default). With `NEURON_LOGICAL_NC_CONFIG=1` in the server's
environment, each physical core is its own logical NeuronCore: a trn2 device
has 8 instead of 4 and a `trn2.48xlarge` 128 instead of 64, and
`STRANDS_NEURON_TP` and `STRANDS_NEURON_CORES` count those cores (copy `i` of
8-core copies takes cores `8i` to `8i+7`, one device each). The routed-experts
kernel and the NKI Library kernels then run on one physical core each, and each
core has half a device's HBM bank (about 12 GB), so the 26B-A4B needs at least
8 cores per copy at LNC=1. Run every process on a device at the same LNC. For the 26B-A4B, `STRANDS_NEURON_MOE_ROUTED=512` is fastest at LNC=1
(`768` at LNC=2). Several copies:

```bash
export NEURON_LOGICAL_NC_CONFIG=1 STRANDS_NEURON_MOE_ROUTED=512 STRANDS_NEURON_BUCKETS=fine STRANDS_NEURON_THREADS=1
CKPT=StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 CORES=8 COPIES=16 OUT=out tools/neuron/serve_copies.sh
```

**Environment variables.**

| Variable | Default | Effect |
| --- | --- | --- |
| `STRANDS_NEURON_TP` | `16`; `64` for a mixture of experts | NeuronCores (and worker processes) the model is split over. |
| `STRANDS_NEURON_CORES` | first `TP` cores | Which NeuronCores to use, such as `16-31`; sets `NEURON_RT_VISIBLE_CORES`. Lets several servers share an instance. |
| `STRANDS_NEURON_WARM` | `default` | Shapes compiled at start-up: `default`, `none`, or `state:question tokens:questions,...`, such as `512:640:5`. |
| `STRANDS_NEURON_EAGER` | `0` | `1` runs op by op without `torch.compile` (slow; for debugging). |
| `STRANDS_NEURON_CC_OVERLAP` | `0` | `1` passes neuronx-cc's collective/compute overlap option: about 4% faster, but it fails to compile the graphs for states over 4,096 tokens. Use it only when prompts stay below that. Ignored when `NEURON_CC_FLAGS` is set. |
| `STRANDS_NEURON_JOINT_MAX` | `4096` | Longest state, in tokens, packed jointly. Longer states use separate buckets and the NKI flash-attention kernel. |
| `STRANDS_NEURON_NKI_STATE` | `1` | NKI Library `attention_cte` for the state block of long prompts. `0` uses plain PyTorch, which runs out of device memory past about 20K tokens. |
| `STRANDS_NEURON_LAYERS_PER_GRAPH` | `6`; `3` for a mixture of experts on fewer than 16 NeuronCores | Decoder layers per compiled graph for joint buckets. For the 26B-A4B, 3 is faster on one device (30 questions +7.5 % over 6 at LNC=2 TP4) and 6 from 16 NeuronCores: at its default 1 x 64 (LNC=2, routed 768, default buckets, two runs) JevBench one question 29.1-29.2 vs 27.0 requests per second, 30 questions 6.76 vs 6.50, Typed Decisions at 8 clients 36.1-36.2 vs 34.3; at 1 x 32 27.6-27.7 vs 26.4-26.5, 6.36 vs 6.19-6.20, 36.7-36.8 vs 34.9-35.0; at 1 x 16 24.3-24.7 vs 23.6-23.8, 5.66-5.68 vs 5.54-5.55, 32.3-32.5 vs 31.1-31.2. The 16-to-64-core runs had NKI joint attention on from 4,352 tokens, a follow-up change that is not in this branch, so with PyTorch attention here 6 against 3 is unmeasured at those layouts. |
| `STRANDS_NEURON_THREADS` | `4` | PyTorch intra-op threads per worker process. Use `1` when several copies share an instance: each worker keeps a vCPU busy while it serves. |
| `STRANDS_NEURON_PORT` | unused | Ignored, kept so that existing commands still run. The workers' process group meets through a file in a private temporary directory and opens no TCP port. |
| `STRANDS_NEURON_BUCKETS` | `default` | `fine`: joint-packing buckets in 256-token steps from 2,048 to 8,192 tokens and 1,024-token steps up to 16,384 (default: 256-token steps from 2,048 to 4,096, then coarser; both 128-token steps below 2,048), for less padding on many-question prompts at the cost of more compiled graphs. |
| `STRANDS_NEURON_MLP_KERNEL` | `0` | `1` runs each layer's MLP in the NKI Library's `mlp` kernel on buckets of at least `STRANDS_NEURON_MLP_KERNEL_MIN` tokens. It is faster on long prompts and slower on short ones. A mixture of experts ignores it. |
| `STRANDS_NEURON_MLP_KERNEL_MIN` | `2048` | Smallest bucket, in tokens, that uses the MLP kernel when it is on. Shorter buckets keep the PyTorch MLP. |
| `STRANDS_NEURON_HOST_BLAS_THREADS` | `1` | BLAS threads for the readout's matmul on the host (`[rows, hidden] x [hidden, 255]`). The cap holds only while that matmul runs, so the rest of a process that builds the backend in-process keeps numpy's own pool. It applies to every checkpoint: the readout is the same shape for all of them, and one thread does it in well under a millisecond. `0` leaves numpy's default (one thread per vCPU), which slows several copies on one instance. Needs `threadpoolctl` 3.6 or later (the `neuron` extra); without it the pool is left as is and the server logs a warning once. |
| `STRANDS_NEURON_MOE_ROUTED` | `0` (off) | For a mixture of experts: packed prompts of at least this many tokens run each local expert on its routed tokens only, with an NKI kernel, instead of every expert on every token. With the routed kernel's static first chunk, `768` is fastest on one trn2 device at LNC=2: the dense path wins only on shorter prompts. |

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
shape — so clients do not change.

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

What is not a flag yet:

- No `--vision` or `--device` — vLLM picks the one CUDA device it sees,
  and images are refused (see #203).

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
prefix-bidirectional attention safe for prefix caching, and what
`_check_config` refuses.

## Deeper reading

- [designs/inference](../designs/inference.md) — full operator reference,
  calibration notes, and Mac/MLX kernel details.
- [designs/vllm-inference-flow](../designs/vllm-inference-flow.md) —
  vLLM path: plugin opt-in, request shaping, EngineCore patch, readout.
- [Deployment](deployment/local.md) — local, SageMaker, Lambda, and other hosting targets.
