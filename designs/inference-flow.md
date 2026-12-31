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

A request arrives at `POST /v1/systemone`. The inference server validates the request, and hands it off to `DecisionEngine.evaluate` on a worker thread. The engine is the orchestrator; it uses `core/` for prompt construction and answer decoding, and a `Backend` to run the model.

## 2. Text tokenization (core)

`core.prompt.render` uses the Gemma 4 `Tokenizer` (loaded from the checkpoint's `tokenizer.json` and validated at startup) to encode the request's state and each question into token ids. Output is a `RenderedRequest` containing:

- `state_ids`: the shared prefix, as `list[int]`
- `question_ids`: one `list[int]` per question

The state and questions are separated because you only need to perform a forward pass on the state once (with a bidirectional prefix mask). This is then cached and reused for each question.

## 3. Image placeholders (core)

If the request includes images, core cannot tokenize them like it can with text (using a text tokenization algorithm), it instead needs to use a trained ml model to convert image bytes into soft tokens (i.e. the Gemma vision tower). `core/` is torch-free by design, and is not meant to perform ml model inference. Instead the backends (torch, MLX, vLLM, etc) are meant to perform any inference for a request, and return that to the core to translate back to a response.

The Gemma vision tower converts an image into soft tokens by iterating over 48x48 pixel grid of an image. This means that an image needs to be resized and/or padded to fit into an image length and width divisible by 48. Each of these 48x48 pixel blocks ends up representing one soft token. By default, gemma4 can handle up to 280 soft tokens, but can be configured ([ref](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/gemma4#gemma4-vision-model))

Since core is not performing this resize and inference, but still needs to reserve space in the input request (so each token knows its positional index in the input request), it instead inspects each image's **header** to:

- Validates format, byte size, and pixel count (`decode_image`).
- Computes the resized `W × H` (`resized_size`) and the resulting placeholder count `N = (W/48) · (H/48)`, capped at 280 (`soft_tokens`).
- Emits `<|image>` + `N × <|image|>` + `<image|>` into `state_ids` at the right position.

`N` is the contract: the vision tower will produce exactly `N` embedding vectors, which must land in exactly `N` placeholder slots. 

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

E2B and E4B also skip work that no answer reads. The last 20 of E2B's 35 layers, and the last 18 of E4B's 42, share keys and values. Each of them attends with the keys and values of the last earlier layer of its type and computes none of its own, so a token's state in those layers reaches no other token. The readout reads only the final state of each question's last token, so the backend runs only the last two tokens of each prompt through those layers, in a full pass and in every question batch (`backends/transformers_kv_shared.py`). The state's own pass, whose final states nothing reads, stops before them, since they add no keys or values to its cache. The answers stay the same to float rounding. Those layers do 70% of the multiply-adds in E2B's linear layers, because their MLPs are twice as wide, and 42% of E4B's. The 12B, 26B-A4B and 31B share no keys and values, so they run as before. [Skipping what no answer reads in v2 E2B and E4B](../evaluation/results.md#skipping-what-no-answer-reads-in-v2-e2b-and-e4b) has the measurements.

## 7. Readout (core)

Core projects each hidden vector to an answer:

- A bf16 GEMM against a **separate** readout weight (`readout.safetensors`), trained specifically for this task — not the base LM head.
- `tanh(z / c) · c` softcap, then softmax over **only** that question's valid answer codes (not the full 255-code vocabulary).
- Confidence calibration (`confidence.py`).

The engine wraps the answers in `SystemOneResponse`, the server adds `latency_ms`, and the JSON goes back to the client.
