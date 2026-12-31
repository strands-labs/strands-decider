# Local

Run Strands Decider on your own machine or an on-prem box. Good for
development, batch classification jobs, air-gapped environments, and anything
where you don't want traffic leaving the host.

- **When to pick it:** development, batch classification, air-gapped or
  on-prem workloads, and anything where you don't want traffic leaving the
  host.

## Serve it

```bash
pip install strands-decider
strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v1-2610 --port 8000
```

That's it — `POST /v1/systemone` is up on `http://localhost:8000`. See
[Inference server](../inference.md) for the request shape, endpoints, and
flags. Point a Strands agent at it the same way you would any other Decider
deployment; see [Decision models in the Strands SDK](https://strandsagents.com/docs/user-guide/sdk/decision-models/)
for the client wiring.

## Picking a device

`strands-decider serve` auto-detects the best device (`cuda > mps > cpu`), or
pass `--device` explicitly:

- **`--device cuda`** — NVIDIA GPU; fastest for the Gemma 4 models.
- **`--device mps`** — Apple Silicon GPU through PyTorch.
- **`--device mlx`** — Apple Silicon through MLX, 1.4–1.6x faster than MPS
  on the Qwen3.5 model. Needs the `mlx` extra.
- **`--device cpu`** — portable fallback; works everywhere, slower on the
  larger models.

See [designs/inference](../../designs/inference.md#environments-for-serving)
for the full matrix of device × model combinations.

## Concurrency

A v2 model (`-v2-2611`) runs one request at a time by default. Other requests
wait up to `--queue-timeout` seconds (60 by default) for their turn, then get a
503. A request's questions already run together on the device, and requests do
not batch across each other yet, so on one GPU `--max-concurrency N` above 1
only makes them share the device and adds no throughput.

Measured with the repository's benchmark runner (`benchmark/`, standard
preset, 4 questions on its 256-token shape, which the server counts as about
308 tokens with the Gemma 4 chat template), bf16:

| Host | Model | Default (1) | Raised cap |
| --- | --- | --- | --- |
| One H100 | E2B v2 | 15.59 req/s at 32 clients | 8.96 req/s with `--max-concurrency 8` |
| One H100 | 31B v2 | 9.13 req/s at 32 clients | 5.25 req/s with `--max-concurrency 8` |
| One H100 | 26B-A4B v2 | 9.71 req/s at 32 clients | 5.71 req/s with `--max-concurrency 8` |
| One L4 (`ml.g6.xlarge`) | E4B v2 | 6.88 req/s peak | 6.56 req/s peak with `max_concurrency=4` |

So keep the default for a v2 model on one GPU, and add instances, not
concurrency, for more throughput. A v1 model batches concurrent requests on
CUDA, so this does not apply to it ([Inference server](../inference.md)).

## See also

- Source: [`deploy/README.md`](https://github.com/strands-agents/strands-decider/blob/main/deploy/README.md) — the top-level deploy guide in the SDK repo, covering local plus every other target.
