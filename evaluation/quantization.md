# Quantizing the Decider v2 decoder

**Result: the retained E4B variant is CPTC with 21 decoder blocks at 4-bit and 21 at 3-bit.** It holds 8.48 GiB on the GPU against 14.22 GiB for bf16 (−40%), or 3.23 GiB with one lookup table kept in host memory. With the current decoder its accuracy is 0.7475 (floor 0.7320), its ECE 0.0875 (bound 0.0904), and a request takes 0.57 s.

It is not the smallest variant that passes. CPTC 3-bit with Hessians from 2,048 examples holds 0.23 GiB less, and the rule below would keep that one. The operator chose the mix on 2026-12-27: both need more than 8 GiB, so the smaller one fits no smaller GPU, and the mix answers better, by +0.0125 [+0.0020, +0.0240] on the same decisions. What to know about it:

- **It passes only at its refitted temperature, 1.287.** `training.quantize` gives every checkpoint its source's temperature, 1.405, and at that one this variant's ECE is 0.1120, which fails. `quant_bench run --write-temperature` installs the refitted one, as [the commands](#making-the-retained-variant) do. The same holds for every other CPTC and GPTQ variant.
- **The test set helped choose it.** Nine variants were scored on the same 2,000 decisions. Its accuracy margin is 31 of them, against 5 for the 3-bit variant; its ECE margin is narrower, 0.0029 against 0.0088. Confirm it on a second test set before relying on it.
- **Most of what is left on the GPU is one lookup table.** `--host-embeddings` keeps it [in host memory](#memory-below-8-gib): the server then holds 3.23 GiB instead of 8.48, with the same answers and at the same speed.
- **It is still slower than the alternatives.** A request takes 0.57 s, 5.5 times bf16; it took 3.19 s before [the decode was fused](#where-the-time-goes). 4-bit GPTQ holds 0.34 GiB more and answers in 0.41 s. FP8 has the best calibration (ECE 0.0703, better than bf16 by less than the noise), at 10.55 GiB and 0.30 s.

Every number below is E4B on one GPU model and one test set.

## What is being compared

- **Checkpoint:** [`StrandsAgents/strands-decider-E4B-gemma4-v2-2611` at `1717bca`](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v2-2611/tree/1717bca732ba4ef8c8c531fbc9875fafaf858811). Start with E4B; a 26B-A4B follow-up depends on this result. Quantize the already-merged release, not an adapter directory. Leave readout, norms, embeddings and non-decoder towers out of every conversion. The bf16 baseline and every variant use a bf16 projection; soft-cap, temperature and normalization use float32.
- **Layer scope:** the E4B safetensors header has 378 decoder-block weight matrices (4,000,317,440 elements), including key/value projections in KV-sharing blocks. This is a **file count**, not a count of executed linears. [`used_linears`](../training/quantize.py) selects the decoder's `nn.Linear` modules and skips shared K/V projections. Every variant here converted 342 layers, which hold 7.35 GiB of the 13.90 GiB text decoder in bf16.
- **Quality data:** [Typed Decisions at `e6596057`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/e65960574d6012a7d4bdb87bf624ad4c9f9ae5f1), train for fitting temperature (1,200 cases, 6,000 decisions); test for scoring (400 cases, 2,000 decisions). Checked the pinned Parquet files: no shared case ID or canonical JSON state. Each case has five questions. Every run scored all 6,000 and 2,000 rows; none was over the length limit.
- **Quantizer data:** 1,024 synthetic training examples (1.22 M tokens), and 2,048 (2.48 M tokens) for the one variant that says so, drawn with a fixed seed from four tracked files of `data/synthetic/`, joined in the order that [the commands](#making-the-retained-variant) give, for the Hessian and GPTQ activation statistics. Test labels do not fit the quantizer or temperature. Once used to choose variants, this test set is a selection benchmark, not an independent final test of the winner.

## Run and freeze the guard

From the checkout with the `train` and `quant` extras installed, set `CK` to the pinned snapshot directory. For each model directory this command fits on train, scores the same test logits at the shipped and refitted temperatures, and measures single-request serving latency:

```bash
python -m evaluation.quant_bench run "$CK" --device cuda --batch-size 16 --out bf16-r1
```

Run this in three fresh processes (`bf16-r1`, `bf16-r2`, `bf16-r3`) on the same GPU model, software stack, batch size and splits. Use `python -m evaluation.quant_bench compare bf16-r1 bf16-r2 bf16-r3` to check repeat differences and the case-cluster bootstrap. Record the three `result.json` summaries and the following **numerical bounds before running the first quantized E4B checkpoint**:

- `ECE_max = ECE_r1 + max(0.010, repeat_range_ECE, 2 × baseline_ece_se)`. ECE is [`training.evaluate`'s 10-bin server-confidence ECE](../training/evaluate.py), not ECE of the top probability. The bootstrap resamples cases, not individual questions (2,000 draws).
- `accuracy_min = accuracy_r1 − max(0.010, repeat_range_accuracy, 2 × max(repeat_d_accuracy_se))`. Both ranges are max minus min across the **bf16** post-refit scores, and both SEs come from bf16 runs only. `baseline_ece_se` is the case-bootstrap SE of `bf16-r1`'s own ECE, not of a difference; `repeat_d_accuracy_se` is the paired SE of the accuracy difference between two bf16 runs. Never use a variant's SE to widen its own tolerance.
- Pass only if both post-refit bounds hold on the same decisions. Keep a passing variant only if its **serving allocated bytes after load** are lower than the best retained model's. Report serving peak separately: a transient dequantization buffer can erase some or all of the resident saving.

**Frozen numeric bounds (2026-12-25 23:04:45 UTC, before any quantized E4B checkpoint was made):**

| | bf16 r1 / r2 / r3, post refit | Floor | Repeat range | 2 × SE | Bound |
|---|---|---|---|---|---|
| ECE | 0.0739 / 0.0739 / 0.0739 | 0.010 | 0 | **0.0165** | **ECE ≤ 0.0904** |
| Accuracy | 0.7420 / 0.7420 / 0.7420 | **0.010** | 0 | 0 | **accuracy ≥ 0.7320** |

The three runs gave identical scores, so there is no run-to-run noise to widen a bound: the ECE margin comes from which cases are in the test set (the bootstrap), and the accuracy margin is the 0.010 floor, an absolute tolerance rather than observed noise. As an outside check, the bf16 top-probability ECE at the shipped temperature is 0.0278, the 2.8-point gap that the model card reports.

Every variant came after the freeze. The plan was CPTC K=4, CPTC K=3, FP8, GPTQ; **the order that ran was FP8, CPTC K=4, CPTC K=3, GPTQ.** The Hessians that CPTC and GPTQ need ran out of memory twice, so FP8, which needs none, was scored first (December 25, 23:12 to 23:22 UTC) and again for its memory (23:50 to 23:59 UTC). CPTC K=4 was scored by 03:19 UTC on December 26, CPTC K=3 by 05:37 and GPTQ by 05:46. The bounds did not change after any of them. Use [`training.quantize`](../training/quantize.py) to create each checkpoint, then score it and install its refitted temperature:

```bash
python -m evaluation.quant_bench run <variant> --device cuda --batch-size 16 --write-temperature --out <fresh directory>
```

`--write-temperature` changes the variant's own `decision_config.json`, which is a copy, and not the source; don't pass it for the bf16 control. Without it the variant still loads at its source's temperature, not the one that its scores after the refit used. `temperature.installed` in `result.json` says which one the checkpoint loads at. `quant_bench compare bf16-r1 <out>` adds paired differences and KL(bf16 ‖ variant). Test layer exclusions, mixed bit widths or refit size only as separately logged variants under the same bounds.

`StrandsDeciderModel.load(path)` installs `quant/` layers in the merged model and answers at the temperature in `decision_config.json`. `strands-decider serve <path>` loads the same format. What reads only a checkpoint's own weights refuses a directory with a `quant/` folder, because it would pair the original weights with the refitted temperature: `serve-vllm` and `vllm serve` with the plugin, the `deploy/lambda` build, and training (`base_model`, `init_from`, and the base of an `init_from` adapter). A download that left `quant/` out is not an ordinary checkpoint: every reader, `serve` included, compares a Hub download with the repository's file list, and refuses it if the list has the folder and the copy does not. `hf download <repo>` (huggingface_hub 1.23 or later) keeps that list for offline use; a Hub id, cache snapshot or `--local-dir` download whose files cannot be listed (one fetched file by file, for example) is refused, with the command to run. So is a `--local-dir` download whose `quant/` folder is not from the same revision as its weights and `decision_config.json`: `hf download` over another revision does not delete the files that the new one lacks. Download each revision into an empty directory; refitting the temperature in place is fine. Any other directory, such as a copy without the download's `.cache/`, is judged by its folder alone. The PyTorch `per-forward` path stores packed codes and temporarily decodes each weight during its forward; `quant_mode="dequantized"` materializes bf16 weights at load. On CUDA the CPTC decode is one compiled kernel per layer; the products are PyTorch's own. `quant_disk_bytes` counts the packed weights file only: these checkpoint directories **also need the linked original model files**. It is not a standalone footprint or a measurement of GPU savings. Serving latency is p50/p95 across 30 single-case requests after three warm-ups, separate from batched evaluation throughput.

## E4B results log

The CPTC rows were measured with the first decoder, before its decode was fused; the last two rows are the retained variant with the current one. Memory columns are serving allocated after load / peak allocated; both are allocator measurements, not total board VRAM. Accuracy and ECE are reported before / after the refit.

| Variant | Runtime | Resident / peak GiB | Quant file GiB | ECE pre / post | Accuracy pre / post | p50 / p95 s | Decision and reason |
|---|---|---|---|---|---|---|---|
| bf16 merged | bf16 | 14.22 / 14.33 | n/a | 0.1005 / 0.0739 | 0.7420 / 0.7420 | 0.104 / 0.106 | Control. Three runs with identical scores. |
| CPTC 4-bit | PyTorch per-forward | 8.71 / 9.57 | 1.84 | 0.1127 / 0.0887 | 0.7480 / 0.7480 | 3.181 / 3.190 | Passes, by 0.0017 on ECE. Not retained: the 3/4-bit mixes are smaller. |
| CPTC 3-bit | PyTorch per-forward | 8.25 / 9.11 | 1.38 | 0.0919 / 0.0843 | 0.7185 / 0.7185 | 3.165 / 3.170 | **Discard.** Fails on accuracy: 0.7185 against 0.7320. ECE 0.0843 is within 0.0904. Refined below. |
| FP8 | torchao | 10.55 / 10.86 | n/a (convert at load) | 0.1023 / 0.0703 | 0.7425 / 0.7425 | 0.304 / 0.304 | Passes. Not retained: more memory than CPTC 4-bit. |
| GPTQ 4-bit | PyTorch per-forward | 8.82 / 9.18 | 1.95 | 0.1235 / 0.0892 | 0.7400 / 0.7400 | 0.411 / 0.411 | Passes, by 0.0012 on ECE. Not retained: 0.11 GiB more than CPTC 4-bit. |
| CPTC 3/4-bit, 21 blocks at 4-bit | PyTorch per-forward | 8.48 / 9.34 | 1.61 | 0.1114 / 0.0867 | 0.7470 / 0.7470 | 3.188 / 3.202 | **Keep** (operator's choice, 2026-12-27). Passes, by 0.0150 on accuracy and 0.0037 on ECE. The next row and the last are smaller, and less accurate. |
| CPTC 3/4-bit, 10 blocks at 4-bit | PyTorch per-forward | 8.36 / 9.22 | 1.49 | 0.1070 / 0.0830 | 0.7440 / 0.7440 | 3.179 / 3.222 | Passes. Not retained: 0.0030 less accurate than the row above, for 0.12 GiB. |
| CPTC 3-bit, blocks 0 and 41 in bf16 | PyTorch per-forward | 8.54 / 9.41 | 1.31 | 0.0938 / 0.0822 | 0.7190 / 0.7190 | 3.012 / 3.023 | **Discard.** Fails on accuracy, and holds more than either mix. |
| CPTC 3-bit, blocks 13 and 15 in bf16 | PyTorch per-forward | 8.53 / 9.39 | 1.32 | 0.0971 / 0.0822 | 0.7270 / 0.7270 | 3.014 / 3.123 | **Discard.** Fails on accuracy, and holds more than either mix. |
| CPTC 3-bit, 2,048-example Hessians | PyTorch per-forward | 8.25 / 9.11 | 1.38 | 0.1132 / 0.0816 | 0.7345 / 0.7345 | 3.176 / 3.374 | The smallest that passes. Not retained: 0.0125 less accurate than the 21-block mix, for 0.23 GiB. ECE 0.0816 against 0.0904, accuracy 0.7345 against 0.7320, a margin of 0.0025. |
| **CPTC 3/4-bit, 21 blocks at 4-bit** | per-forward, fused decode | 8.48 / 8.81 | 1.61 | 0.1120 / 0.0875 | 0.7475 / 0.7475 | 0.574 / 0.580 | **Retained.** Passes, by 0.0155 on accuracy and 0.0029 on ECE. |
| the same, `--host-embeddings` | per-forward, fused decode | **3.23 / 3.56** | 1.61 | 0.1120 / 0.0875 | 0.7475 / 0.7475 | 0.573 / 0.606 | The same predictions. |

Paired differences from bf16 after the refit, with 95% case-bootstrap intervals:

| Variant | Refitted temperature | Accuracy | ECE | KL(bf16 ‖ variant) |
|---|---|---|---|---|
| CPTC 4-bit | 1.289 | +0.0060 [−0.0025, +0.0150] | +0.0148 [−0.0004, +0.0254] | 0.0101 |
| CPTC 3-bit | 1.356 | **−0.0235 [−0.0365, −0.0105]** | +0.0104 [−0.0068, +0.0279] | 0.0415 |
| FP8 | 1.251 | +0.0005 [−0.0055, +0.0065] | −0.0036 [−0.0155, +0.0089] | 0.0016 |
| GPTQ 4-bit | 1.196 | −0.0020 [−0.0140, +0.0095] | +0.0153 [−0.0035, +0.0312] | 0.0252 |
| CPTC 3/4-bit, 21 blocks at 4-bit | 1.286 | +0.0050 [−0.0035, +0.0145] | +0.0128 [−0.0003, +0.0256] | 0.0116 |
| CPTC 3/4-bit, 10 blocks at 4-bit | 1.288 | +0.0020 [−0.0075, +0.0125] | +0.0090 [−0.0060, +0.0240] | 0.0164 |
| CPTC 3-bit, blocks 0 and 41 in bf16 | 1.346 | **−0.0230 [−0.0365, −0.0100]** | +0.0083 [−0.0084, +0.0262] | 0.0411 |
| CPTC 3-bit, blocks 13 and 15 in bf16 | 1.333 | **−0.0150 [−0.0285, −0.0020]** | +0.0083 [−0.0104, +0.0232] | 0.0316 |
| CPTC 3-bit, 2,048-example Hessians | 1.255 | −0.0075 [−0.0200, +0.0040] | +0.0076 [−0.0079, +0.0224] | 0.0341 |
| CPTC 3/4-bit, 21 blocks at 4-bit, fused decode | 1.287 | +0.0055 [−0.0035, +0.0150] | +0.0136 [+0.0008, +0.0268] | 0.0115 |

bf16 ships with temperature 1.405 and refits to 1.263.

- **CPTC against GPTQ at 4 bits.** The test set does not separate them on accuracy (+0.0080 [−0.0040, +0.0205]) or ECE (−0.0005 [−0.0182, +0.0172]). CPTC stays closer to the bf16 probabilities: its KL is 2.5 times smaller.
- **Refitting the temperature matters.** Before the refit, CPTC 4-bit (0.1127), FP8 (0.1023), GPTQ (0.1235) and bf16 itself (0.1005) are all above the ECE bound. Recalibrate for the data being served, quantized or not.
- **3 bits buys little.** All 42 blocks at 3-bit save 0.46 GiB over 4-bit, because the weights left in bf16 (the embeddings above all) dominate by then. The mix with ten blocks at 4-bit gets 0.35 GiB of that.
- **The CPTC saving is real at inference,** in memory, with the `per-forward` runtime: weights stay packed on the GPU and are decoded layer by layer. With `dequantized` the saving is on disk only.

### Refining the 3-bit variant

CPTC 3-bit missed the accuracy floor, so each refinement was tried under the same frozen bounds. The arms, and the rule for choosing the next mix, were fixed before any of them was scored.

- **Which blocks are sensitive.** `quant_bench sensitivity` puts one block's 3-bit weights at a time into the bf16 model and measures the KL from the bf16 answers, on 100 cases of the **train** split. The test split did not choose blocks. The ten most sensitive are blocks 10 to 19, in the middle of the decoder, led by 15 and 13; the first and last blocks rank 25th and 33rd of 42.
- **Mixed 3/4-bit.** The more sensitive half at 4-bit passed, so the most sensitive quarter (10 blocks) was next, and it passed too. A smaller share was not tried. The most it could still save is 0.11 GiB.
- **Hessian sample size.** Doubling the examples from 1,024 to 2,048, with the same table, seed and layers, moves 3-bit accuracy from 0.7185 to 0.7345: +0.0160 [+0.0045, +0.0280], outside the noise, at no cost in memory. This is one seed. The 4-bit and mixed variants were not encoded again with the larger sample, so whether they gain too is unknown.
- **Exclusions.** Leaving two blocks in bf16 costs more memory than ten blocks at 4-bit, and fails: the first and last block recover nothing (0.7190), and the two most sensitive recover part of the loss (0.7270).

`training.quantize mix` makes the mixes and exclusions from the finished 3-bit and 4-bit checkpoints without encoding again. A layer's codes depend only on its own weights, Hessians, table and signs, so the result is what `cptc --bits-of` and `--skip` write; a test checks that they are bit-identical. A mix has the source's temperature, whatever its inputs were calibrated to, so it has to be calibrated itself.

`merge` and `mix` check each layer's name and shape against the source model, not only against the input's own files. A source checkpoint is known by its content. If it has moved since the encoding, as from a cloud host, pass `--source <its directory now>`; a checkpoint with any other weights, readout or settings is refused. The digest that this compares reads the whole source, 16 GB for E4B.

### Making the retained variant

From the repository root. `CK` is the pinned snapshot directory, and the row order matters, because the seed draws from it. The 21 blocks at 4-bit are the more sensitive half, as `sensitivity` ranks them:

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
(cd data/synthetic && cat generated_v16.jsonl generated_v18.jsonl adequacy_gen.jsonl flips_v20.jsonl) > rows.jsonl
sha256sum rows.jsonl  # 632b371e705dfc87d3eff6751ede72b9149a67dda07f677df7d04d4a7c90e574
python -m training.quantize tables codes.json --bits 4,3 --depth 16 --samples 4194304 --rounds 30
for a in 0 6 12 18 24 30 36; do
  python -m training.quantize hessians "$CK" --data rows.jsonl --out h1024 --n 1024 --layers $a:$((a + 6))
done
for k in 3 4; do
  python -m training.quantize cptc "$CK" cptc$k --bits $k --depth 16 --tables codes.json \
    --hessians h1024 --group-layers 1 --group-tiles 4096
done
python -m evaluation.quant_bench sensitivity "$CK" cptc3 --out sensitivity.json
python -m training.quantize mix cptc-mix cptc3 --other cptc4 \
  --take "$(for b in $(seq 2 21) 25; do printf 'layers.%d.,' $b; done)"
python -m evaluation.quant_bench run cptc-mix --batch-size 16 --reuse-decoded --write-temperature --out cptc-mix-result
```

For the 10-block mix, take blocks 10 to 19. For the smallest variant that passes, collect the Hessians with `--n 2048`, encode at 3 bits only and skip the mix.

The last two rows of the results table are the finished mix scored without `--reuse-decoded`, which gives the same scores. Each run fits its own copy of the mix, because `--write-temperature` changes the temperature that the scores before the refit use. `mix` makes a copy at the source's 1.405 without encoding again, and `--out` must be new:

```bash
TAKE="$(for b in $(seq 2 21) 25; do printf 'layers.%d.,' $b; done)"
python -m training.quantize mix fused cptc3 --other cptc4 --take "$TAKE"
python -m evaluation.quant_bench run fused --batch-size 16 --write-temperature --out fused-result
python -m training.quantize mix fused-host cptc3 --other cptc4 --take "$TAKE"
python -m evaluation.quant_bench run fused-host --batch-size 16 --host-embeddings --write-temperature --out fused-host-result
```

### Memory below 8 GiB

Gemma 4 E4B's per-layer embedding table is 5.25 GiB in bf16, and it is only looked up by token. `strands-decider serve <path> --host-embeddings` keeps it in host memory, as does `StrandsDeciderModel.load(path, host_embeddings=True)`. Both were scored on all 2,000 test decisions, with the same predictions:

| Per-layer embedding table | Server, resident / peak GiB | Evaluation, resident / peak GiB (batch 16) | p50 request |
|---|---|---|---|
| On the GPU | 8.48 / 8.81 | 8.17 / 10.87 | 0.574 s |
| In host memory | **3.23 / 3.56** | **2.92 / 5.62** | 0.573 s |

So this, not the step from 4 to 3 bits, decides which GPU the model fits. These are allocator figures: the CUDA context and long prompts come on top. No GPU of 8 GiB or less was tried.

### Where the time goes

Measured on 2026-12-27 on the retained variant, one RTX PRO 4500. A request decodes each of the 342 layers twice, once for the shared state and once for its questions. The first decoder spent its time in unfused PyTorch operations. The median of 20 requests:

| Decoder | p50 request | Largest change in a probability |
|---|---|---|
| First | 3.17 s | |
| Decode fused into one GPU kernel per layer (`torch.compile`) | 0.97 s | 0 |
| Hadamard transforms as two or three small matrix products | 2.87 s | 0.017 |
| Both, as committed | 0.57 s | |

The two single changes were timed as prototypes. The fused decode gives the same bits. The transforms change the order of float32 operations, so the guard was run again: against the first decoder, accuracy moves by +0.0005 [−0.0030, +0.0040] and ECE by +0.0008 [−0.0047, +0.0065]. The kernel is compiled at the first request, about 4 s, which `serve` does before it starts to listen.

Would C++ or Rust help?

- **Not at inference.** It is GPU work, and `torch.compile` already generates the kernel. What is left above bf16's 0.10 s is mostly the two transforms of each layer.
- **Perhaps for the encoder.** Encoding is almost all trellis search, already compiled for the GPU: at 5,150 tiles per second (K=4) the search alone accounts for the 49 minutes that E4B took. A one-thread AVX-512 port in C++ gives the same codes on all 256 tiles tried, at 278 tiles per second for K=4 and 185 for K=3, against 5,150 and 3,817 on the GPU. About 20 cores would match this GPU if it scaled perfectly, which was not tried. The port is not in this repository.
- **Not for the Hessians.** They are forward and backward passes of the model, 72 minutes for 1,024 examples.

### How the runs were made

One `g7.8xlarge` (RTX PRO 4500 Blackwell, 32 GB), 2026-12-25 and 26, torch 2.16.0+cu132, transformers 5.27.1, torchao 0.18.0, batch size 16.

- The refinements ran on 2026-12-26 on another machine with the same GPU model and package versions. A bf16 control there gave exactly the predictions of the first host (KL 0), so the rows share one table and one guard.
- CPTC tables: L=16, 2^22 samples, 30 Lloyd rounds and 10 damped: 3.934 effective bits at K=4 and 2.943 at K=3 on a Gaussian source. Encoding E4B took 49 minutes at K=4 and 73 at K=3, after 72 minutes for the Hessians. The 2,048-example Hessians took 183 minutes and that encoding 88.
- CPTC 3-bit, its refinements and GPTQ were scored with `--reuse-decoded`: each weight is decoded once for the quality pass, with bit-identical outputs. Memory and latency of every variant use the real per-forward path.
- The FP8 row joins two runs of the same model. The first gives the scores before the refit; its serving memory was wrong, because the harness had not freed the evaluated model. The second, after that fix, gives memory and latency. The scores after the refit are the same in both.
- GPTQ was encoded on the CPU, from the same activation statistics.

Not measured: E2B, 12B, 31B and 26B-A4B; upstream's bitsandbytes loader (`--quantization`) under this guard; the other CPTC variants with the fused decode; a second test set for the retained variant; a mix with fewer than ten blocks at 4-bit.

## Claims checked

| Claim | Finding |
|---|---|
| Gemma 4 + `lora/` + `head.safetensors` | **Partly holds.** The E4B v2 release has a Gemma 4 backbone, merged model weights and a bf16 `readout.safetensors`; there is no adapter directory to merge a second time. See the pinned checkpoint and [`training/export_v2.py`](../training/export_v2.py). |
| `python -m training.evaluate calibrate <dir> --data <rows>` | **Holds.** For v2 it writes the global `temperature` into `decision_config.json`. `--split calib` is the CLI default, not a required extra flag. The benchmark uses the same fitter with an explicit, separate train split. |
| CPTC is within 0.07 bits of ideal and has the lowest KL | **The bit figure reproduces; "lowest KL" holds only against GPTQ here.** This port gets 3.934 effective bits on a Gaussian source at K=4, L=16, 0.066 from ideal. On E4B, CPTC 4-bit has a lower KL to bf16 than GPTQ 4-bit (0.0101 and 0.0252); FP8 is lower still, at twice the bits. The paper: [Computed Permutation Trellis Coding, Muhammed Fatih Balın](https://huggingface.co/papers/2611.22019), [paper](https://arxiv.org/pdf/2611.22019): 3.93 effective bits on a Gaussian source at K=4, L=16. Lower KL than the tested QTIP codebooks on Llama 3.1 8B/70B Instruct is not a KL, ECE or accuracy result on Gemma. No author encoder/kernel link found on the paper page or in the paper. |
| Latest Neuron SDK includes CPTC | **Compiler names found; no usable public path identified.** AWS lists [Neuron 2.34.0, November 30, 2026](https://github.com/aws-neuron/aws-neuron-sdk/blob/300fb9d1dc0ec63a53a0ff94cccb2cbb44a92592/about-neuron/whats-new.rst). In the inspected [Neuron wheels](https://pip.repos.neuron.amazonaws.com/), `neuronx-cc` 2.29.16866.0 contains `Dtype CPTC1`…`CPTC7` and `DequantFmt CPTC` in `neuronxcc/starfish/lib/libwalrus.so`. These names are not an encoder, supported API, or runnable kernel. No exposed encoder or dequantization path was found in the inspected SDK/compiler/NKI sources and packages. |
| Needs custom GPU kernels unless on Trainium 4 | **Not for correctness.** Plain PyTorch can encode and decode the format. The paper's GPU timing used fused kernels; its Trn4 encoder timing was cycle-level simulation, not a silicon run. The inspected Neuron compiler exposes Trn1–3 targets; the local host has no Neuron device. For speed a fused kernel matters, but `torch.compile` can make it: a request takes 5.5 times as long as in bf16, against 30 times unfused ([where the time goes](#where-the-time-goes)). |
| CPTC saves 75–80%; AWQ/GPTQ saves 70–75% | **Holds for the quantized layers, not for the model.** Those layers shrink by 75.0% (CPTC 4-bit), 81.2% (CPTC 3-bit) and 73.5% (GPTQ). Serving memory falls by 38.7%, 42.0% and 38.0% (40.4% for the retained mix), because about half of the E4B decoder is embeddings and other weights that stay in bf16. AWQ was not run. |
| FP8 on 205 linears shifts ECE by 0.006–0.015 | **Did not hold.** E4B has 342 converted linears. FP8 moved ECE by +0.002 before the refit and −0.004 after, both inside the noise. |
| 4-bit AWQ/GPTQ drifts more on E2B/E4B than on 12B/31B | **Not checked.** Only E4B was run. |
| Calibration degrades before accuracy | **Mixed.** At 4 bits the measured ECE rises (CPTC +0.015, GPTQ +0.015, both intervals just include 0) and accuracy does not move. At 3 bits with 1,024-example Hessians accuracy is what fails, with ECE inside the bound. |

### Port differences relevant to interpretation

The port uses a float32 reconstruction table rather than E2M5, two-sided randomized Hadamard conditioning, one scale per matrix, and a decision-readout Fisher (sampled-label NLL) rather than a next-token loss. Defaults target L=16, Q=6, T=256 and the paper's coefficient pairs, with half the paper's damped Lloyd rounds in the runs above and fewer samples and rounds by default. The earlier CPU Gaussian checks at L=8, 10 and 12 were format checks, not a reproduction of the L=16 paper number. The encoder keeps one cost per group of 2^K predecessor states and, on CUDA, compiles the trellis step with `torch.compile`; on CPU its codes are bit-identical to the direct Viterbi search, compiled or not, at L=16 for K=4 and K=3. On the RTX PRO 4500 compiling makes it about ten times faster (about 5,500 tiles of 256 values per second at K=4). See [`quant/cptc.py`](../src/strands_decider/quant/cptc.py) and [`training/quantize.py`](../training/quantize.py) for the recipe.
