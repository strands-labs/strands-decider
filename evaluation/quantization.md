# Quantizing the Decider v2 decoder

**Result: CPTC 3-bit, encoded with Hessians from 2,048 examples, is the smallest E4B variant that passes the guard, and the one this climb retains.** It holds 8.25 GiB on the GPU against 14.22 GiB for bf16 (−42%), with ECE 0.0816 (bound 0.0904) and accuracy 0.7345 (floor 0.7320). The same encoding with Hessians from 1,024 examples fails, at 0.7185. Four limits come with the result:

- **It passes only at its refitted temperature, 1.255.** `training.quantize` gives every checkpoint its source's temperature, 1.405, and at that one this variant's ECE is 0.1132, which fails. `quant_bench run --write-temperature` installs the refitted one, as [the commands](#refining-the-3-bit-variant) do. The same holds for every other variant's score after the refit.
- **It passes narrowly, and the test set helped choose it.** The accuracy margin is 5 decisions of 2,000. Nine variants were scored on those decisions and the retained one is the smallest that passed, so its margins are optimistic. Confirm it on a second test set before relying on it.
- **For 0.11 GiB more there is a safer choice.** With decoder blocks 10 to 19 at 4-bit and the rest at 3-bit, the model holds 8.36 GiB and scores 0.7440, 24 decisions above the floor, with ECE 0.0830.
- **Neither is ready to serve.** The plain PyTorch decoder takes 3.18 s per request, 30 times bf16. With the decoders in this repository, 4-bit GPTQ holds 0.57 GiB more and answers in 0.41 s. FP8 has the best calibration (ECE 0.0703, better than bf16 by less than the noise), at 10.55 GiB and 0.30 s.

Every number below is E4B on one GPU model and one test set.

## What is being compared

- **Checkpoint:** [`StrandsAgents/strands-decider-E4B-gemma4-v2-2611` at `1717bca`](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v2-2611/tree/1717bca732ba4ef8c8c531fbc9875fafaf858811). Start with E4B; a 26B-A4B follow-up depends on this result. Quantize the already-merged release, not an adapter directory. Leave readout, norms, embeddings and non-decoder towers out of every conversion. The bf16 baseline and every variant use a bf16 projection; soft-cap, temperature and normalization use float32.
- **Layer scope:** the E4B safetensors header has 378 decoder-block weight matrices (4,000,317,440 elements), including key/value projections in KV-sharing blocks. This is a **file count**, not a count of executed linears. [`used_linears`](../training/quantize.py) selects the decoder's `nn.Linear` modules and skips shared K/V projections. Every variant here converted 342 layers, which hold 7.35 GiB of the 13.90 GiB text decoder in bf16.
- **Quality data:** [Typed Decisions at `e6596057`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/e65960574d6012a7d4bdb87bf624ad4c9f9ae5f1), train for fitting temperature (1,200 cases, 6,000 decisions); test for scoring (400 cases, 2,000 decisions). Checked the pinned Parquet files: no shared case ID or canonical JSON state. Each case has five questions. Every run scored all 6,000 and 2,000 rows; none was over the length limit.
- **Quantizer data:** 1,024 synthetic training examples (1.22 M tokens), and 2,048 (2.48 M tokens) for the one variant that says so, drawn with a fixed seed from four tracked files of `data/synthetic/`, joined in the order that [the commands](#refining-the-3-bit-variant) give, for the Hessian and GPTQ activation statistics. Test labels do not fit the quantizer or temperature. Once used to choose variants, this test set is a selection benchmark, not an independent final test of the winner.

## Run and freeze the guard

From the checkout with the `train` and `quant` extras installed, set `CK` to the pinned snapshot directory. For each model directory this command fits on train, scores the same test logits at the shipped and refitted temperatures, and measures single-request serving latency:

```bash
python -m evaluation.quant_bench run "$CK" --device cuda --batch-size 16 --out bf16-r1
```

Run this in three fresh processes (`bf16-r1`, `bf16-r2`, `bf16-r3`) on the same GPU model, software stack, batch size and splits. Use `python -m evaluation.quant_bench compare bf16-r1 bf16-r2 bf16-r3` to check repeat differences and the case-cluster bootstrap. Record the three `result.json` summaries and the following **numerical bounds before running the first quantized E4B checkpoint**:

- `ECE_max = ECE_r1 + max(0.010, repeat_range_ECE, 2 × baseline_ece_se)`. ECE is [`training.evaluate`'s 10-bin server-confidence ECE](../training/evaluate.py), not ECE of the top probability. The bootstrap resamples cases, not individual questions (2,000 draws).
- `accuracy_min = accuracy_r1 − max(0.010, repeat_range_accuracy, 2 × max(repeat_d_accuracy_se))`. Both ranges are max minus min across the **bf16** post-refit scores; both paired SEs are from **bf16 vs bf16**. Never use a variant's SE to widen its own tolerance.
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

`StrandsDeciderModel.load(path)` installs `quant/` layers in the merged model and answers at the temperature in `decision_config.json`. `strands-decider serve <path>` loads the same format. The PyTorch `per-forward` path stores packed codes and temporarily decodes each weight during its forward; `quant_mode="dequantized"` materializes bf16 weights at load. Neither is a fused kernel. `quant_disk_bytes` counts the packed weights file only: these checkpoint directories **also need the linked original model files**. It is not a standalone footprint or a measurement of GPU savings. Serving latency is p50/p95 across 30 single-case requests after three warm-ups, separate from batched evaluation throughput.

## E4B results log

Memory columns are serving allocated after load / peak allocated; both are allocator measurements, not total board VRAM. Accuracy and ECE are reported before / after the refit.

| Variant | Runtime | Resident / peak GiB | Quant file GiB | ECE pre / post | Accuracy pre / post | p50 / p95 s | Decision and reason |
|---|---|---|---|---|---|---|---|
| bf16 merged | bf16 | 14.22 / 14.33 | n/a | 0.1005 / 0.0739 | 0.7420 / 0.7420 | 0.104 / 0.106 | Control. Three runs with identical scores. |
| CPTC 4-bit | PyTorch per-forward | 8.71 / 9.57 | 1.84 | 0.1127 / 0.0887 | 0.7480 / 0.7480 | 3.181 / 3.190 | Passes, by 0.0017 on ECE. Retained until the 3/4-bit mixes below. |
| CPTC 3-bit | PyTorch per-forward | 8.25 / 9.11 | 1.38 | 0.0919 / 0.0843 | 0.7185 / 0.7185 | 3.165 / 3.170 | **Discard.** Fails on accuracy: 0.7185 against 0.7320. ECE 0.0843 is within 0.0904. Refined below. |
| FP8 | torchao | 10.55 / 10.86 | n/a (convert at load) | 0.1023 / 0.0703 | 0.7425 / 0.7425 | 0.304 / 0.304 | Passes. Not retained: more memory than CPTC 4-bit. |
| GPTQ 4-bit | PyTorch per-forward | 8.82 / 9.18 | 1.95 | 0.1235 / 0.0892 | 0.7400 / 0.7400 | 0.411 / 0.411 | Passes, by 0.0012 on ECE. Not retained: 0.11 GiB more than CPTC 4-bit. |
| CPTC 3/4-bit, 21 blocks at 4-bit | PyTorch per-forward | 8.48 / 9.34 | 1.61 | 0.1114 / 0.0867 | 0.7470 / 0.7470 | 3.188 / 3.202 | Passes, and replaced CPTC 4-bit. Not retained: the next row is smaller. |
| CPTC 3/4-bit, 10 blocks at 4-bit | PyTorch per-forward | 8.36 / 9.22 | 1.49 | 0.1070 / 0.0830 | 0.7440 / 0.7440 | 3.179 / 3.222 | Passes, and replaced the row above. Not retained: the last row is smaller. |
| CPTC 3-bit, blocks 0 and 41 in bf16 | PyTorch per-forward | 8.54 / 9.41 | 1.31 | 0.0938 / 0.0822 | 0.7190 / 0.7190 | 3.012 / 3.023 | **Discard.** Fails on accuracy, and holds more than either mix. |
| CPTC 3-bit, blocks 13 and 15 in bf16 | PyTorch per-forward | 8.53 / 9.39 | 1.32 | 0.0971 / 0.0822 | 0.7270 / 0.7270 | 3.014 / 3.123 | **Discard.** Fails on accuracy, and holds more than either mix. |
| CPTC 3-bit, 2,048-example Hessians | PyTorch per-forward | 8.25 / 9.11 | 1.38 | 0.1132 / 0.0816 | 0.7345 / 0.7345 | 3.176 / 3.374 | **Keep.** Passes: ECE 0.0816 against 0.0904, accuracy 0.7345 against 0.7320, a margin of 0.0025. |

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

`training.quantize mix` makes the mixes and exclusions from the finished 3-bit and 4-bit checkpoints without encoding again. A layer's codes depend only on its own weights, Hessians, table and signs, so the result is what `cptc --bits-of` and `--skip` write; a test checks that they are bit-identical:

```bash
python -m evaluation.quant_bench sensitivity "$CK" cptc3 --out sensitivity.json
python -m training.quantize mix cptc-mix cptc3 --other cptc4 \
  --take layers.10.,layers.11.,layers.12.,layers.13.,layers.14.,layers.15.,layers.16.,layers.17.,layers.18.,layers.19.
python -m evaluation.quant_bench run cptc-mix --batch-size 16 --reuse-decoded --write-temperature --out cptc-mix-result
```

A mix has the source's temperature, whatever its inputs were calibrated to, so it needs the last command too.

A source checkpoint is known by its content. If it has moved since the encoding, as from a cloud host, pass `--source <its directory now>`; a checkpoint with any other weights, readout or settings is refused. The digest that this compares reads the whole source, 16 GB for E4B.

These commands make the retained variant from the repository root. `CK` is the pinned snapshot directory, and the row order matters, because the seed draws from it:

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
(cd data/synthetic && cat generated_v16.jsonl generated_v18.jsonl adequacy_gen.jsonl flips_v20.jsonl) > rows.jsonl
sha256sum rows.jsonl  # 632b371e705dfc87d3eff6751ede72b9149a67dda07f677df7d04d4a7c90e574
python -m training.quantize tables codes.json --bits 4,3 --depth 16 --samples 4194304 --rounds 30
for a in 0 6 12 18 24 30 36; do
  python -m training.quantize hessians "$CK" --data rows.jsonl --out h2048 --n 2048 --layers $a:$((a + 6))
done
python -m training.quantize cptc "$CK" cptc3-2048 --bits 3 --depth 16 --tables codes.json \
  --hessians h2048 --group-layers 1 --group-tiles 4096
python -m evaluation.quant_bench run cptc3-2048 --batch-size 16 --reuse-decoded --write-temperature --out cptc3-2048-result
```

The run recorded in the table did not pass `--write-temperature`. Its fitted temperature was installed in the finished checkpoint afterwards, and a plain `StrandsDeciderModel.load` of that checkpoint, scored on the same 2,000 decisions at the temperature it loaded, passes the guard: ECE 0.0824, accuracy 0.7350. This check used `quant_mode="dequantized"`, so its scores differ slightly from the `per-forward` row.

### How the runs were made

One `g7.8xlarge` (RTX PRO 4500 Blackwell, 32 GB), 2026-12-25 and 26, torch 2.16.0+cu132, transformers 5.27.1, torchao 0.18.0, batch size 16.

- The refinements ran on 2026-12-26 on another machine with the same GPU model and package versions. A bf16 control there gave exactly the predictions of the first host (KL 0), so the rows share one table and one guard.
- CPTC tables: L=16, 2^22 samples, 30 Lloyd rounds and 10 damped: 3.934 effective bits at K=4 and 2.943 at K=3 on a Gaussian source. Encoding E4B took 49 minutes at K=4 and 73 at K=3, after 72 minutes for the Hessians. The 2,048-example Hessians took 183 minutes and that encoding 88.
- CPTC 3-bit, its refinements and GPTQ were scored with `--reuse-decoded`: each weight is decoded once for the quality pass, with bit-identical outputs. Memory and latency of every variant use the real per-forward path.
- The FP8 row joins two runs of the same model. The first gives the scores before the refit; its serving memory was wrong, because the harness had not freed the evaluated model. The second, after that fix, gives memory and latency. The scores after the refit are the same in both.
- GPTQ was encoded on the CPU, from the same activation statistics.

Not measured: E2B, 12B, 31B and 26B-A4B; upstream's bitsandbytes loader (`--quantization`) under this guard; a fused CPTC kernel; a second test set for the retained variant; a mix with fewer than ten blocks at 4-bit.

## Claims checked

| Claim | Finding |
|---|---|
| Gemma 4 + `lora/` + `head.safetensors` | **Partly holds.** The E4B v2 release has a Gemma 4 backbone, merged model weights and a bf16 `readout.safetensors`; there is no adapter directory to merge a second time. See the pinned checkpoint and [`training/export_v2.py`](../training/export_v2.py). |
| `python -m training.evaluate calibrate <dir> --data <rows>` | **Holds.** For v2 it writes the global `temperature` into `decision_config.json`. `--split calib` is the CLI default, not a required extra flag. The benchmark uses the same fitter with an explicit, separate train split. |
| CPTC is within 0.07 bits of ideal and has the lowest KL | **The bit figure reproduces; "lowest KL" holds only against GPTQ here.** This port gets 3.934 effective bits on a Gaussian source at K=4, L=16, 0.066 from ideal. On E4B, CPTC 4-bit has a lower KL to bf16 than GPTQ 4-bit (0.0101 and 0.0252); FP8 is lower still, at twice the bits. The paper: [Computed Permutation Trellis Coding, Muhammed Fatih Balın](https://huggingface.co/papers/2611.22019), [paper](https://arxiv.org/pdf/2611.22019): 3.93 effective bits on a Gaussian source at K=4, L=16. Lower KL than the tested QTIP codebooks on Llama 3.1 8B/70B Instruct is not a KL, ECE or accuracy result on Gemma. No author encoder/kernel link found on the paper page or in the paper. |
| Latest Neuron SDK includes CPTC | **Compiler names found; no usable public path identified.** AWS lists [Neuron 2.34.0, November 30, 2026](https://github.com/aws-neuron/aws-neuron-sdk/blob/300fb9d1dc0ec63a53a0ff94cccb2cbb44a92592/about-neuron/whats-new.rst). In the inspected [Neuron wheels](https://pip.repos.neuron.amazonaws.com/), `neuronx-cc` 2.29.16866.0 contains `Dtype CPTC1`…`CPTC7` and `DequantFmt CPTC` in `neuronxcc/starfish/lib/libwalrus.so`. These names are not an encoder, supported API, or runnable kernel. No exposed encoder or dequantization path was found in the inspected SDK/compiler/NKI sources and packages. |
| Needs custom GPU kernels unless on Trainium 4 | **Not for correctness.** Plain PyTorch can encode and decode the format. The paper's GPU timing used fused kernels; its Trn4 encoder timing was cycle-level simulation, not a silicon run. The inspected Neuron compiler exposes Trn1–3 targets; the local host has no Neuron device. For speed, yes: unfused, a request takes 30 times as long as in bf16. What fusion would recover on E4B is unmeasured. |
| CPTC saves 75–80%; AWQ/GPTQ saves 70–75% | **Holds for the quantized layers, not for the model.** Those layers shrink by 75.0% (CPTC 4-bit), 81.2% (CPTC 3-bit) and 73.5% (GPTQ). Serving memory falls by 38.7%, 42.0% and 38.0% (41.2% for the ten-block mix), because about half of the E4B decoder is embeddings and other weights that stay in bf16. AWQ was not run. |
| FP8 on 205 linears shifts ECE by 0.006–0.015 | **Did not hold.** E4B has 342 converted linears. FP8 moved ECE by +0.002 before the refit and −0.004 after, both inside the noise. |
| 4-bit AWQ/GPTQ drifts more on E2B/E4B than on 12B/31B | **Not checked.** Only E4B was run. |
| Calibration degrades before accuracy | **Mixed.** At 4 bits the measured ECE rises (CPTC +0.015, GPTQ +0.015, both intervals just include 0) and accuracy does not move. At 3 bits with 1,024-example Hessians accuracy is what fails, with ECE inside the bound. |

### Port differences relevant to interpretation

The port uses a float32 reconstruction table rather than E2M5, two-sided randomized Hadamard conditioning, one scale per matrix, and a decision-readout Fisher (sampled-label NLL) rather than a next-token loss. Defaults target L=16, Q=6, T=256 and the paper's coefficient pairs, with half the paper's damped Lloyd rounds in the runs above and fewer samples and rounds by default. The earlier CPU Gaussian checks at L=8, 10 and 12 were format checks, not a reproduction of the L=16 paper number. The encoder keeps one cost per group of 2^K predecessor states and, on CUDA, compiles the trellis step with `torch.compile`; on CPU its codes are bit-identical to the direct Viterbi search, compiled or not, at L=16 for K=4 and K=3. On the RTX PRO 4500 compiling makes it about ten times faster (about 5,500 tiles of 256 values per second at K=4). See [`quant/cptc.py`](../src/strands_decider/quant/cptc.py) and [`training/quantize.py`](../training/quantize.py) for the recipe.
