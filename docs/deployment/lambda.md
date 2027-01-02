# Lambda

Serverless: no GPU, no instance to reserve, nothing standing between requests.
The SDK's [`deploy/lambda/`](https://github.com/strands-agents/strands-decider/tree/main/deploy/lambda) CDK stack builds an arm64 image with the Gemma 4 E2B
Decider (`StrandsAgents/strands-decider-E2B-gemma4-v2-2611`) baked in, its decoder and vision
tower quantized to Q8_0 for [llama.cpp](https://github.com/ggml-org/llama.cpp), and creates one
Lambda function behind an IAM-authenticated Function URL. Requests take seconds. The stack serves
model checkpoints with a `decision_config.json`; v1 model checkpoints are not supported, nor
are quantized ones from `training.quantize`. To
serve a v1 model on Lambda, check out release `v0.5.0` (`git checkout v0.5.0`) and follow
`deploy/lambda/README.md` there.

- **When to pick it:** triage, moderation, routing queues, batch scoring,
  pre-action checks — decisions that can wait seconds, at volumes where a
  GPU would sit idle. For a per-tool-call guard inside an agent loop,
  serve on a GPU instead.

## Deploy

Requires an AWS account, Node.js 22+, awscurl + AWS CLI v2 for testing.

```bash
git clone https://github.com/strands-agents/strands-decider
cd strands-decider/deploy/lambda
npm install
npx cdk bootstrap aws://<account>/<region>
npx cdk deploy
```

CDK builds the image in CodeBuild (~10 min) and publishes the function. The
Function URL is in `cdk deploy`'s outputs. SnapStart is on by default: the
deploy loads the model once and snapshots it, and new execution environments
restore from the snapshot in about 5 s. The snapshot costs about $39 a month
while the stack exists. With `-c snapstart=false`, the first requests after a
deploy can take minutes while the function reads its 5.2 GB of model files, so
call `GET /health` until it answers before you send traffic.

## Call it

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

The URL only accepts SigV4-signed requests from principals with
`lambda:InvokeFunctionUrl` and `lambda:InvokeFunction`. Direct `aws lambda invoke`
works too, with the request as the event payload.

## CDK context knobs

Set in `cdk.json`, or pass `-c key=value` to `cdk deploy`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `model` | `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` | A model checkpoint with a `decision_config.json`: a Hub id, or an `s3://bucket/prefix/` URI; names the stack. |
| `model_revision` | `main` | The Hub revision; a commit pins the deploy. |
| `model_digest` | empty | The checkpoint's manifest digest; the build refuses any other. |
| `max_request_tokens` | `16384` | Cap on one request's state-plus-questions tokens; `0` for no limit. |

## Delete it

```bash
npx cdk destroy                       # the default model
npx cdk destroy -c model=<the model>  # any other deployed model
```

Removes the function, its versions, the log groups, ECR repo, CodeBuild
project, and IAM roles.

## Lambda Managed Instances (GPU)

A separate CDK stack at [`deploy/lambda-gpu/`](https://github.com/strands-agents/strands-decider/tree/main/deploy/lambda-gpu) serves the same
`POST /v1/systemone` API on a CUDA GPU under [Lambda Managed Instances](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu.html).
Same torch + CUDA code path as [SageMaker](sagemaker.md), so the engine sees
the model's full weights and the GPU does the forward pass. The stack
defaults to T4 (`g4dn`) for availability; switch to L4 with
`-c instance_types=g6.xlarge,g6.2xlarge -c accelerator_memory_gb=24`.

- **When to pick it:** Low-latency agent-loop guards, per-tool-call
  checks, and moderate-throughput classifiers behind SQS / EventBridge /
  direct `Invoke`. Requires an EC2 GPU vCPU quota; Event Functions only —
  no Function URL, no synchronous HTTP.

### Deploy

```bash
git clone https://github.com/strands-agents/strands-decider
cd strands-decider/deploy/lambda-gpu
npm install
npx cdk bootstrap aws://<account>/<region>
npx cdk deploy
```

CodeBuild builds the image (~15 min — torch + CUDA layers + model
download), publishes to an ECR repository in the stack, and creates the
function with a Lambda capacity provider over the configured GPU instance
types.

### Call it

```bash
aws lambda invoke --function-name <FunctionArn> --cli-binary-format raw-in-base64-out \
  --payload '{"state": "Help! My payouts have been failing for 3 days!",
              "questions": {"is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"}}}' \
  answer.json
cat answer.json
```

```json
{"model": "strands-decider-2B-qwen3.5-v1-2610",
 "answers": {"is_urgent": {"type": "noul", "noul": 0.86}},
 "usage": {"input_tokens": 86, "output_tokens": 1},
 "latency_ms": 42.5}
```

Same JSON works as an SQS message body or an EventBridge event `detail`.

### Delete it

```bash
npx cdk destroy                    # the default model
npx cdk destroy -c model=<Hub id>  # any other deployed model
```

Removes the function, capacity provider, VPC, ECR repository, CodeBuild
project, log groups, and IAM roles. Log groups default to
`RemovalPolicy.RETAIN`; delete them from the CloudWatch console if you want
to drop their retained cost.

## See also

- **CPU stack:** [`deploy/lambda/`](https://github.com/strands-agents/strands-decider/tree/main/deploy/lambda) — [full README](https://github.com/strands-agents/strands-decider/blob/main/deploy/lambda/README.md). Measurements, limits, cost, the image build's checks, and debugging.
- **GPU stack:** [`deploy/lambda-gpu/`](https://github.com/strands-agents/strands-decider/tree/main/deploy/lambda-gpu) — [full README](https://github.com/strands-agents/strands-decider/blob/main/deploy/lambda-gpu/README.md). CDK context knobs, capacity-provider wiring, image-build caveats.
