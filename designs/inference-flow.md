# v2 Inference Flow

How a request moves through the v2 inference server (`src/strands_decider`).

## Overview

```mermaid
flowchart LR
    client[Client]

    subgraph server[Inference server]
        direction LR

        subgraph core[Core]
            direction TB
            req([Request])
            tok[Tokenize text<br/>→ token ids]
            meta[Compute image metadata<br/>→ N placeholders, W×H]
            head[Readout head<br/>→ answer + confidence]
            req -->|text| tok
            req -->|image| meta
        end

        subgraph backend[Backend]
            direction TB
            txtemb[Embed text ids<br/>→ text vectors]
            imgemb[Vision tower<br/>→ image embeddings]
            merge[Splice into<br/>decoder input]
            decoder[[Gemma 4 decoder<br/>forward pass]]
            txtemb -->|L vectors| merge
            imgemb -->|N vectors| merge
            merge -->|merged embeddings| decoder
        end

        tok -->|token ids| txtemb
        meta -->|image bytes| imgemb
        decoder -->|hidden state| head
    end

    client -->|request| req
    head -->|response| client
```

## 1. Routing

A request arrives at `POST /v1/systemone`. `FastAPI` (`server._decision_app`) validates the JSON into a `core.Request` and hands it off to `DecisionEngine.evaluate` on a worker thread. The engine is the orchestrator; it uses `core/` for prompt construction and answer decoding, and a `Backend` to run the model.

## 2. Text tokenization (core)

`core.prompt.render` uses the Gemma 4 `Tokenizer` (loaded from the checkpoint's `tokenizer.json` and validated at startup) to encode the request's state and each question into token ids. Output is a `RenderedRequest` containing:

- `state_ids`: the shared prefix, as `list[int]`
- `question_ids`: one `list[int]` per question

## 3. Image placeholders (core)

If the request includes images, core cannot tokenize them: `core/` is torch-free by design (so the same renderer can feed the transformers, MLX, and future vLLM backends), and the vision tower is a torch sub-module of `Gemma4ForConditionalGeneration` with device-resident weights — it belongs to the backend.

Instead, core inspects each image's **header only**:

- Validates format, byte size, and pixel count (`decode_image`).
- Computes the resized `W × H` (`resized_size`) and the resulting placeholder count `N = (W/48) · (H/48)`, capped at 280 (`soft_tokens`).
- Emits `<|image>` + `N × <|image|>` + `<image|>` into `state_ids` at the right position.

`N` is the contract: the vision tower will produce exactly `N` embedding vectors, which must land in exactly `N` placeholder slots. `check_image_processor()` validates at load that the checkpoint's `processor_config.json` agrees with this count.

## 4. Hand-off to the backend

Core passes to `Backend.forward(state, questions, images)`:

- `state_ids` (with image placeholders already embedded in the id sequence)
- `questions` (one id list per question)
- the original image bytes, untouched

At this point the input is fully specified at the token level; only the pixels remain to be turned into embeddings.

## 5. Image encoding (backend)

If images are present, the backend (`TransformersBackend`):

- Decodes pixels and resizes to the `W × H` core already committed to.
- Runs them through Gemma 4's image processor (with the processor's own resize disabled — core owns resize) and vision tower + multimodal projector.
- Embeds the text ids with the decoder's embedding table, then **replaces** the `N` placeholder embeddings with the `N` vision embeddings at those positions.

The result is a single merged embedding sequence: text embeddings and image embeddings interleaved as the prompt dictates.

## 6. Decoder forward pass (backend)

The merged embeddings go through Gemma 4's decoder layers under the `prefix_bidir` attention mask (every layer, sliding-window layers included):

- The state attends to itself bidirectionally.
- Each question attends to the full state plus itself, never to another question.

To avoid redundant work, the state is encoded once into a `StateCache`; each question batch then runs with the state's keys/values frozen. The backend returns the final-norm hidden state at each question's last token, as `[questions, hidden]` float32.

## 7. Readout (core)

Core projects each hidden vector to an answer:

- A bf16 GEMM against a **separate** readout weight (`readout.safetensors`), trained specifically for this task — not the base LM head.
- `tanh(z / c) · c` softcap, then softmax over **only** that question's valid answer codes (not the full 255-code vocabulary).
- Confidence calibration (`confidence.py`).

The engine wraps the answers in `SystemOneResponse`, the server adds `latency_ms`, and the JSON goes back to the client.
