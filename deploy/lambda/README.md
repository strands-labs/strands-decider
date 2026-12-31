# Serving on AWS Lambda

This guide deploys a strands-decider model as an AWS Lambda function in your AWS account, on arm64
CPUs, with no GPU and no instance to reserve. Lambda starts execution environments as requests
arrive, runs as many side by side as the traffic needs, and bills per request. One AWS CDK stack
builds the image and creates the function. The function answers `POST /v1/systemone` as
`strands-decider serve` does ([designs/inference.md, Serve](../../designs/inference.md#serve)), and
`GET /health`, behind an IAM-authenticated Function URL, and takes the same request as a direct
invocation.

The function serves model checkpoints with a `decision_config.json`, which hold a Gemma 4 model in
its base's multimodal layout and a token readout
([designs/architecture.md, The v2 token readout](../../designs/architecture.md#the-v2-token-readout)).
The default is `StrandsAgents/strands-decider-E2B-gemma4-v2-2611`, which answers over text and
images. E2B is the only size that fits, because E4B's text decoder alone fills the 10,240 MB
function; the build refuses a converted model over 6 GB.

> [!WARNING]
> This deploy serves only v2 model checkpoints, which have a `decision_config.json`. v1 model
> checkpoints, which have a `strands_decider_config.json` instead, are not supported, and their
> build fails. To serve a v1 model checkpoint on Lambda, check out release `v0.5.0`, the last
> release whose Lambda deploy serves v1 models (the 2B Qwen3.5 models only), and follow
> `deploy/lambda/README.md` in that checkout:
>
> ```bash
> git checkout v0.5.0
> cd deploy/lambda
> ```
>
> You can also serve v1 models with [deploy/sagemaker](../sagemaker/README.md),
> [deploy/eks](../eks/README.md) (the 2B models) or [deploy/lambda-gpu](../lambda-gpu/README.md).

The package's torch-free core ([src/strands_decider/core](../../src/strands_decider/core)) renders,
checks and reads each request. The decoder and the base model's vision tower run in
[llama.cpp](https://github.com/ggml-org/llama.cpp), quantized to Q8_0, through
`strands_decider.backends.llama_cpp`. llama.cpp decodes the state, its text tokens and image rows
together, once, as one non-causal batch, and then each question on top of it under the
`prefix_bidir` mask, with no sliding window. On a pre-release E2B checkpoint, a one-question
request of 250 tokens took 1.5 to 2.3 s, and one of 4,100 tokens 48 to 65 s
([Measurements](#measurements)).
That suits decisions that can wait seconds, at volumes where a GPU would sit idle, such as
triaging tickets or documents as they arrive, moderation and routing queues, batch scoring, or a
check before an agent's consequential action. For a guard on every tool call of an agent loop,
serve on a GPU ([deploy/README.md](../README.md)).

To follow this guide you need:

- An AWS account, and credentials that can deploy CloudFormation stacks that create IAM roles.
- Node.js 22 or later. It runs the AWS CDK through `npx`, so you do not install the CDK
  separately.
- [awscurl](https://github.com/okigan/awscurl) (`pip install awscurl`), to test the function,
  and the AWS CLI v2, to read its logs.

Install the CDK app's dependencies, and bootstrap CDK once for each account and region:

```bash
cd deploy/lambda
npm install
npx cdk bootstrap aws://<account>/<region>
```

## 1. Deploy

```bash
npx cdk deploy
```

This builds the image in AWS CodeBuild, then creates the function and publishes its first
version. The build takes about 10 minutes ([What the build does](#what-the-build-does)). With
[SnapStart](#snapstart), on by default, publishing the version also loads the model and snapshots
it, which took 1 to 12 minutes more; a new execution environment then restores from the snapshot
in about 5 s, and the deploy's first requests are not slow.

With `-c snapstart=false`, a new image's files reach a new execution environment lazily, and the
function reads its 5.2 GB of model files before it answers, so the first requests after a deploy
are slow. In four deploys, the first request ran 826 s once and past the 15-minute timeout three
times, which the Function URL returns as a 502. Requests in the minute after a timeout may get a
500 from Lambda itself, and the next environments took 3 to 10 minutes. Later environments read
the files in 20 to 40 s and answer their first request in 30 to 80 s, though an environment on a
host that has not cached the image still takes 6 to 8 minutes. Without SnapStart, call
`GET /health` after each deploy until it answers before you send traffic:

```bash
awscurl --service lambda --region <region> <FunctionUrl>health
```

## 2. Test it

```bash
awscurl --service lambda --region <region> -X POST -H 'content-type: application/json' \
  -d '{"state": "Help! My payouts have been failing for 3 days!",
       "questions": {"is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"}}}' \
  <FunctionUrl>v1/systemone
```

```json
{
  "model": "strands-decider-E2B-gemma4-v2-2611-q8_0",
  "answers": {"is_urgent": {"type": "noul", "noul": 0.9266}},
  "usage": {"input_tokens": 100, "output_tokens": 1},
  "latency_ms": 993.18
}
```

`<FunctionUrl>` is in `cdk deploy`'s outputs. The URL accepts only SigV4-signed requests from
principals with `lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` on the function. A direct
invocation, for Step Functions and other AWS callers that invoke it synchronously, takes the
request as the event and returns the response:

```bash
aws lambda invoke --function-name <FunctionArn> --cli-binary-format raw-in-base64-out \
  --payload '{"state": "Help! My payouts have been failing for 3 days!",
              "questions": {"is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"}}}' \
  answer.json
```

A request may carry `images`, base64 PNG, JPEG, WebP or GIF images, which go first in the state
([Limits](#limits)):

```bash
awscurl --service lambda --region <region> -X POST -H 'content-type: application/json' \
  -d '{"state": "The checkout page after the user tapped Pay.",
       "images": ["'"$(base64 < screenshot.png | tr -d '\n')"'"],
       "questions": {"paid": {"type": "noul", "instructions": "Did the payment succeed?"}}}' \
  <FunctionUrl>v1/systemone
```

## Debugging

The function's output, including any error while the model loads, is in CloudWatch Logs. Each
request writes a line with its latency, its tokens, the host's CPU (`cpu_part`: 0xd0c is
Graviton2, 0xd40 Graviton3, 0xd4f Graviton4), its wait for the model load (above 0 on a new
execution environment), and the milliseconds the images, the state and each question took:

```bash
aws logs tail <LogGroup from the stack outputs> --region <region> --since 1h --follow
```

If the image build fails, `cdk deploy` fails with a link to the CodeBuild log, and CloudFormation
rolls the stack back. The build's log group belongs to the stack, so when a stack's first deploy
fails, the rollback deletes the log with the rest of the stack. To keep it, deploy with
`npx cdk deploy --no-rollback`, and run `npx cdk destroy` once you have read it.

## What `cdk deploy` creates

`cdk deploy` creates one CloudFormation stack per model, named after it
(`strands-decider-e2b-gemma4-v2-2611-lambda` for the default). An `s3://` checkpoint's stack is
named after the last part of its prefix with 8 hex digits of the URI's sha256 after it, so that
checkpoints of one name in different places get stacks of their own, and with `model-` before it
if it starts with a digit. The stack holds the following resources:

1. The image, built from `Dockerfile` for `linux/arm64` by a CodeBuild project
   ([deploy-time-build](https://github.com/cdklabs/deploy-time-build)) on its `XLARGE` instance,
   and published to an ECR repository in the stack ([What the build does](#what-the-build-does)).
2. The function: arm64, 10,240 MB (the most Lambda gives, and the only size with 6 vCPUs), a
   15-minute timeout, and a log group that keeps two weeks. Its `live` alias points at the latest
   version, and the Function URL serves the alias. Each deploy that changes the function publishes
   a new version and deletes the one before. With SnapStart, Lambda keeps a snapshot of the
   version's environment, once its model has loaded, and deletes it with the version.
3. The log groups of the CodeBuild project and of deploy-time-build's trigger function, which also
   keep two weeks.

## Configuration

Every setting is a CDK context value. Change it in `cdk.json`, or pass `-c key=value` to
`cdk deploy`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `model` | `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` | A model checkpoint with a `decision_config.json`: a Hugging Face Hub id, or an `s3://bucket/prefix/` URI of a checkpoint directory in the same account, whose objects are not encrypted with a customer-managed KMS key. It names the stack. |
| `model_revision` | `main` | A Hub checkpoint's revision: a branch, a tag or a commit. A commit pins the deploy. |
| `model_digest` | empty | The checkpoint's manifest digest ([What the build does](#what-the-build-does)). The build refuses a checkpoint with another. |
| `max_request_tokens` | `16384` | The most tokens one request may forward, the state once plus every question; `0` for no limit ([Limits](#limits)). |
| `snapstart` | `true` | Restore new execution environments from a snapshot taken once the model has loaded, when a version is published; `false` reads the model from the image in each new environment ([SnapStart](#snapstart)). |

`cdk deploy` rebuilds the image when the source or the `model`, `model_revision` or `model_digest`
setting changes, not when the files behind a branch or an `s3://` prefix do. To serve new files
there, set `model_revision` to their commit or `model_digest` to their digest.

## What the build does

`scripts/build_native.sh` fetches llama.cpp at the commit in `LLAMA_CPP_REV` (release b12383) and
applies the patch in `patches/`, which lets the shim make Gemma 4's full-attention layers
non-causal. It checks the patch first and stops if it does not apply. It then builds llama.cpp and
`function/shim.c` into one library for Graviton2 and later, and fails if the library is not arm64
or holds an instruction Graviton2 lacks (i8mm, bf16, SVE). `scripts/shim_check.py` then converts a
tiny random Gemma 4 checkpoint with the build's converter and vision-only mmproj step, in f32, and
runs it in that library against transformers (tests/test_llama_cpp_shim.py runs the same check).
The build fails unless the conversion, the `prefix_bidir` mask, state reuse, the image rows and the
answers are the reference's.

The build then reads the checkpoint. A Hub checkpoint is read at the commit `model_revision`
resolves to, with each LFS file checked against the sha256 the Hub records. An `s3://` checkpoint
is read with the CodeBuild project's role, which the stack grants read access to that prefix only.
The build records the checkpoint's manifest digest, the sha256 of the lines `<sha256>  <file>`, one
for each file at the checkpoint's top level, dotfiles such as the Hub's `.gitattributes` included,
in code-point order of the names. With `model_digest` it refuses any other. The build log prints the digest
(`checkpoint manifest digest <sha256>`), and on Linux this command computes it in the checkpoint's
directory:

```bash
find -L . -maxdepth 1 -type f -printf '%f\n' | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum
```

`scripts/build_artifact.py` checks the checkpoint as the function will, so a checkpoint without a
`decision_config.json` fails the build before anything is converted. So does a quantized checkpoint
from `training.quantize`: a directory with a `quant/` folder, or a download that left it out or kept
it from another revision. The converter would read its original weights, not the quantized ones that
its temperature was fitted for. Deploy the checkpoint it was made from. A local download that cannot
tell, such as one fetched file by file, fails with the `hf download` command that settles it. The
script then converts the checkpoint with llama.cpp's own `convert_hf_to_gguf.py`, in two parts:

- the decoder to BF16, then to Q8_0 with `llama-quantize`, the lowest-precision type that keeps
  the reference's answers (4.95 GB for E2B);
- the vision tower and its projection with `--mmproj`, at Q8_0 (0.23 GB), without the audio
  tower, which would not fit beside them. The build fails if its pixel normalization or patch size
  is not the image processor's. On Graviton the Q8_0 tower encodes an image about three times as
  fast as the f16 one (about 9 s against 25 s on Graviton2), and answers as closely to the
  reference.

The arm64 build's files are byte-identical to an x86 build's. `artifact.json` in the image records
each file's size and sha256, the checkpoint and its manifest digest, and the llama.cpp commit.

## What it costs

At us-east-1 prices, a request costs $0.000133 for each second it runs (10 GB of arm64 at
$0.0000133334 per GB-second), so a one-question request of 250 tokens costs $0.0003 on Graviton2.
CloudWatch Logs adds $0.50 per GB ingested, and a request writes a few hundred bytes.

While nobody calls the function, the stack is billed for the image's storage in ECR, at $0.10 per
GB-month (the model files in it are 5.2 GB), and for SnapStart's snapshot of the live version, at
$0.0000015046 per GB-second, about $39 a month at 10 GB. Each new execution environment restored
from the snapshot adds $0.0014 ($0.0001397998 per GB). With `-c snapstart=false`, the stack costs
only the image's storage at rest, and new environments start slowly ([Deploy](#1-deploy)).

## Measurements

The table below gives the server-side median latency of warm requests, measured in us-east-1 on a
pre-release Gemma 4 E2B model checkpoint with a `decision_config.json` (prompt `strands-chat`),
with the Q8_0 decoder and Q8_0 vision tower the build makes.

| Request | Graviton2 | Graviton3 | Cost on Graviton2 |
| --- | --- | --- | --- |
| 250 tokens, one question | 2.3 s | 1.5 s | $0.0003 |
| 1,100 tokens, one question | 12.1 s | 7.8 s | $0.0016 |
| 4,100 tokens, one question | 65 s | 48 s | $0.0087 |
| one photo and three questions, 570 tokens | 14.6 s | 10.2 s | $0.0019 |
| four photos and two questions, 8,131 tokens | 228 s | 175 s | $0.030 |

Each image takes 8.8 s to encode on Graviton2 and 6.3 s on Graviton3, before its 250 to 280 state
tokens. Graviton4 hosts, which Lambda also gives, ran 250 tokens in 1.5 s and one photo with three
questions in 8.1 s. Lambda picks the host, so expect a mix; the log line of each request names its
CPU ([Debugging](#debugging)). The state is decoded once per request, so asking several questions
in one request takes much less time than asking them in separate requests.

Max Memory Used, which counts the page cache, was 8,388 MB on every one of 75 requests, the
16,384-token ones and those with four images included, 1.8 GB under the 10,240 MB limit. That
figure is the environment's peak while it loads, when it reads the whole model file. Afterwards
the function drops the per-layer embedding table, 2.5 GB of the decoder's file of which a request
reads a few rows, from the page cache. With the table kept, and the f16 vision tower, a prompt of
8,131 tokens with four images reached 10,077 MB, and requests were no faster (2.9 s at 250 tokens
on Graviton2, against 2.3 s with the table dropped).

The answers agree with the reference runtime (transformers, bf16, the same rendered prompts and
pixels) and with the same files on x86:

| Requests | Questions | Top answer as the reference's | Mean largest probability difference | Top answer as on x86 |
| --- | --- | --- | --- | --- |
| text, 250 to 6,500 tokens, one to three questions | 177 | 175 | 0.009 | 176 |
| 40 photos in 35 requests: one to four images, PNG, JPEG, WebP and GIF, strips 640 x 40 and 30 x 371, an empty state, long states | 104 | 104 | 0.008 | 104 |

Both differences from the reference are near-ties, with a gap of at most 0.007 between its top two
answers. The text rows came partly from a deploy with the f16 vision tower, whose decoder is the
same; a deploy of this build gave the reference's top answer to 53 of 53 text questions and 104 of
104 image questions, with mean largest probability differences of 0.008 and 0.008. Through the
same runtime on x86, the Q8_0 decoder gave the reference's top answer on 99.08% of 1,200 prompts,
with a mean absolute probability difference of 0.0104.

## Limits

- A prompt, the state with its image placeholders plus one question, may be at most the
  checkpoint's `max_length_validated` tokens, 32,768 for the default model; a longer one gets a
  422. The request limit below is lower by default, so it bounds a prompt first.
- Images are PNG, JPEG, WebP or GIF, each of at most 16,777,216 pixels (4096 x 4096). They go
  first in the state, each as up to 280 tokens. Their number is not limited, but the prompt's
  length bounds how many fit. The request limit below counts an image only as its tokens, and each
  image takes 8.8 s to encode on Graviton2, so a request with many images can run past the
  timeout.
- A request may forward at most `max_request_tokens` tokens, the state once plus every question,
  16,384 by default; the function applies the same limit when `DECIDER_MAX_REQUEST_TOKENS` is
  unset, and `0` lifts it. The limit keeps the slowest request measured inside the 15-minute
  timeout on Graviton2, the slowest host Lambda gives. That request, 4 images and an 8,000-token
  state followed by 137 questions (16,366 tokens), took 546 to 557 s there. The same state with
  121 questions of another type (16,327 tokens) took 499 s on Graviton3. A 24,576-token version of
  the 137-question request, in a build with the f16 vision tower, ran past the timeout on
  Graviton2. A text state of 15,888 tokens with one question, the longest state the limit allows
  but for the question, took 333 s on Graviton3 (329 s of it the state), and raised Max Memory
  Used to 9,213 MB, 1 GB under the function's 10,240 MB: llama.cpp decodes the whole state in one
  batch, so its buffers grow with the state. It has not been timed on Graviton2, where the other
  requests ran about 1.3 to 1.5 times as long. A limit above the default, or `0`, allows a longer
  state, which may run the environment out of memory as well as past the timeout.
- Every limit is checked before any image is decoded or any token is run. Through the Function
  URL, an invalid request, one over a limit, or one with an image that cannot be read gets a 422
  that says why, and a failure in the function gets a 500. A direct invocation fails with a
  function error in each case.
- A Function URL request is at most 6 MB, base64 images included.
- An execution environment serves one request at a time. Lambda scales by adding environments.
- SnapStart is on by default ([SnapStart](#snapstart)).

## SnapStart

Without SnapStart, every new execution environment reads the 5.2 GB model from the image before it
can answer: 30 to 80 s on a host that has the image cached, and from 3 minutes to past the
15-minute timeout on the first hosts after a deploy ([Deploy](#1-deploy)). With SnapStart, the model loads once, when a version is published, and Lambda
snapshots that environment. New environments restore from the snapshot instead. It is on by
default (`snapstart` in cdk.json); to turn it off:

```bash
npx cdk deploy -c snapstart=false
```

Measured on E2B in us-west-2 (December 2026), with 22 environments forced by concurrent requests:

| | Without SnapStart | With SnapStart |
| --- | --- | --- |
| New environment ready | 30 s to past the 15-minute timeout | 4.6 to 6.6 s (`Restore Duration`) |
| Cold request, at the client | the same, plus the request | 5 to 7.5 s |
| First text answer on the new environment | about 1 s | 0.9 s on Graviton3, 1.4 s on Graviton2 |

A restored environment's first text answer was no slower than a warm one's, and each environment
used 8,057 MB of memory. Its first image request (one image, 912x672 after the image processor)
took 8.3 s on Graviton3 and 12.3 s on Graviton2, about 0.4 s more than the same request once warm:
the image's encoding, 5.8 s and 8.5 s, is the same either way. Lambda shut idle environments down
within about 13 minutes, so with light traffic most requests start one.

Not measured yet: a restore after hours with no traffic, and a restore on a host that has not
cached the image. Before the snapshot, the function drops the per-layer embedding table's pages
from the page cache, as it does without SnapStart, so a restored environment reads those rows from
the image as requests need them; on such a host its first requests may be slower than above.

What it costs and risks:

- **The deploy waits for the model load.** Publishing the version runs the load, within the
  function's 15-minute timeout, and Lambda ran it twice for one version: 61 s and 709 s. A load
  past 15 minutes fails the deploy, and CloudFormation keeps the version it had.
- **Lambda bills the snapshot** for as long as the version exists, whether or not it serves
  requests (about $39 a month at 10 GB), and each restore ($0.0014)
  ([What it costs](#what-it-costs)).
  CloudFormation deletes the version a deploy replaces, with its snapshot.
- **A restored environment can be on another host, with another CPU.** llama.cpp is built for
  Graviton2, the oldest host Lambda gives, but numpy chose its kernels for the snapshot's host when
  it was imported. Restores on Graviton2 and Graviton3 answered correctly; the host the snapshot
  was taken on was not recorded then, and is now (`snapshot_cpu_part`).

The first invocation in each environment logs an `environment` line: how it started, whether it
was restored, its host's CPU and, with SnapStart, the snapshot's. Lambda's `REPORT` line gives `Restore Duration`. In CloudWatch
Logs Insights, on the stack's `LogGroup`:

```
fields @timestamp, @message
| filter @message like /environment|Restore Duration|Init Duration/
| sort @timestamp desc
```

## Deleting it

```bash
npx cdk destroy                      # the default model
npx cdk destroy -c model=<the model>  # any other model you deployed
```

This deletes everything that model's `cdk deploy` created: the function, its versions, the alias
and Function URL, the log groups, the ECR repository with the image, the CodeBuild project and the
roles. deploy-time-build's trigger function can write to its log group once more while it handles
its own deletion, which leaves that
group behind (`/aws/lambda/*-DeployTimeBuildCustomRes-*`, at most a few hundred KB).

A stack that an earlier version of this app deployed for a v1 model checkpoint is deleted the same
way, with `npx cdk destroy -c model=<its model>`. That stack did not own the log groups CodeBuild
and the trigger function write to, so they stay: `/aws/codebuild/ContainerImageBuildArm64*` and
`/aws/lambda/*-DeployTimeBuildCustomRes-*`, at most a few hundred KB each.
