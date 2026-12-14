# Benchmark pitfalls

Review these before running or interpreting the suite.

## Environment identity

An environment represents one compute setup. Do not put endpoints backed by different SageMaker
instance types in one environment even if they serve related models. The runner verifies the live
instance type but cannot detect every relevant host change, so keep the YAML hardware description
and pricing current.

Run remote latency measurements from a client near the endpoint when network latency matters.
Client placement is recorded, but laptop-to-region latency is still part of the measured
round-trip. For SageMaker, follow [aws.md](aws.md) and run the client in the endpoint region before
making an in-region latency claim.

## Model coverage

A full run means every model listed in the environment, not every model published by the project.
List only models that fit and are supported on that target host. Missing a model-to-endpoint entry
in a SageMaker environment is a configuration error.

## Warm-up and request waves

Each repetition warms one request per concurrent client using the same worker pool. Warm-up work is
not timed. This avoids treating first-use setup as steady-state latency, but the suite does not
measure cold starts.

A throughput point needs multiple waves of requests. The runner requires at least twice as many
measured requests as the maximum concurrency. Do not raise concurrency without also raising the
request count.

## Input calibration and caches

The workload calibrates the four target input lengths using `usage.input_tokens` reported by the
server. Calibration failures, truncation, or refusals must be fixed rather than silently dropping
the 4,096-token case.

Half the requests deliberately reuse an encoded state and half use unique states. Preserve this
mix when evaluating caching changes. Cache hit rate and state-encoding time may explain a result,
but they are not broad headline metrics.

## Throughput claims

The highest point in the fixed sweep is only the best observed throughput. If concurrency 32 is
still rising, say that the benchmark did not locate the ceiling. Small non-monotonic changes can
come from noise; use the repetitions and adjacent points before diagnosing saturation.

Batching gains depend strongly on input length. A long single request may already keep the GPU
busy, so adding rows mostly increases latency; a shorter request may leave enough execution
capacity for a larger forward to improve throughput. On the same E2B Gemma 4 model and
`ml.g4dn.xlarge` endpoint, the observed concurrency-1-to-peak gain was about 5% at 1,024 input
tokens but about 33% at 256 input tokens. Treat these values as one measured example, not a
portable expectation.

Do not conclude that batching is ineffective from one input size. Keep the canonical headline
shape fixed for baseline comparisons, but use short and representative production-length shapes
as controlled diagnostics when evaluating batching. Compare concurrency scaling within each
shape; do not present the higher absolute throughput of a shorter request as an implementation
improvement. Also report the latency increase required to reach peak throughput.

Failure-free throughput matters. Timeouts, refusals, incomplete answer sets, OOMs, and server
crashes cannot be excluded from the interpretation merely because successful requests were fast.

## VPC Block Public Access

An account-level VPC Block Public Access (BPA) policy set to `block-ingress` or
`block-bidirectional` drops return traffic for the SSM agent's outbound call to
`ssm.<region>.amazonaws.com` at the IGW. A fresh EC2 client never registers with SSM, so
`run_on_ec2.py` hangs or returns `InvalidInstanceId`, and interactive SSH into the instance
times out even with a correct security group. The failure looks like an EC2 problem because
`describe-instance-status` returns `ok/ok`; the drop is above the SG and NACL layer.

Verify before launching:

```bash
aws ec2 describe-vpc-block-public-access-options --region REGION
```

If `InternetGatewayBlockMode` is anything but `off`, add a bidirectional exclusion for the VPC
the benchmark client will use (the default VPC for `run_on_ec2.py`):

```bash
aws ec2 describe-vpc-block-public-access-exclusions --region REGION
aws ec2 create-vpc-block-public-access-exclusion --region REGION \
    --vpc-id vpc-... --internet-gateway-exclusion-mode allow-bidirectional
```

`run_on_ec2.py` runs this check as a preflight and fails fast with the exact commands above
when no exclusion is in place, so no EC2 or IAM resources are created against a VPC that
cannot host a reachable SSM session.

## Baselines and artifacts

The first standard run becomes the accepted baseline; later compatible runs become candidates.
Promote only after reviewing the comparison. Promotion replaces aggregate benchmark artifacts, so
the accepted baseline represents the current accepted implementation rather than a historical
archive.

Do not edit `manifest.json` or copy a candidate manually to bypass compatibility checks. Do not
expect raw request samples: the suite intentionally persists aggregate data only.
