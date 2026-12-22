---
name: deploy-decider
description: >
  Install, run, and manage the Strands Decider HTTP server (`strands-decider serve`) on a
  user-owned EC2 instance over SSM, and swap the served model without re-provisioning. Use when
  the user wants to host the pip server on their own EC2 (not SageMaker, Lambda, or EKS); when
  they want to point an existing deployment at a different model checkpoint; or when they want to
  check or tear down such a deployment. The skill does not provision EC2 — the instance must
  already exist and be reachable through SSM.
---

# Deploy Strands Decider to EC2

This skill drives [`scripts/deploy_to_ec2.py`](scripts/deploy_to_ec2.py). The script targets an
EC2 instance **the user already owns** and manages the server as a systemd unit
(`strands-decider.service`). No SSH is required: every remote step runs through SSM
`AWS-RunShellScript`, and there are no inbound ports to open.

The other options under [`deploy/`](../../deploy/) (SageMaker, Lambda, Lambda-GPU, EKS) are
managed cloud alternatives. Use this skill when the user wants a plain long-running HTTP server
on their own instance — typically a GPU instance for throughput, or a CPU instance for small
checkpoints and smoke testing.

Read [references/pitfalls.md](references/pitfalls.md) before changing `deploy_to_ec2.py` or
debugging a failure on a new OS/instance combination. It records the real traps hit on first
deploys (dash vs. bash, Triton's gcc/dev-headers requirement, request-schema shape, model-load
cutover behaviour).

## Scope and safety

- The script **never creates or terminates EC2 instances**. The target instance is passed in by
  `--instance-id`.
- Every remote action is a shell command sent through SSM. The caller's AWS credentials need
  `ssm:SendCommand`, `ssm:GetCommandInvocation`, and `ec2:DescribeInstances` for the target.
- The server binds to `0.0.0.0:8000` by default so it can be reached on any attached
  interface — but this is only *potentially* public: a request from the public internet also
  needs the security group to open the port. **The `/v1/systemone` endpoint has no built-in
  auth**, so if you open the SG, open it only to specific CIDRs (your IP, a jump host, your
  VPC) or front the server with an authenticated reverse proxy. For ad-hoc access from a
  laptop, prefer SSM port-forwarding over opening the SG at all.
- To keep the server loopback-only, pass `--host 127.0.0.1` on `deploy` or
  `swap-model --host 127.0.0.1` on a running deployment.
- `swap-model` and `uninstall` restart or remove a running service. Confirm the target instance
  with the user before the first call in a session, and before any `uninstall`.

## Prerequisites on the target instance

- Amazon Linux 2023 or Ubuntu 22.04+ (the script installs `uv`, `python3.12`, `curl`, `tar`).
- The SSM agent is online (`aws ssm describe-instance-information` lists the instance as
  `Online`).
- An instance role that lets the server pull the model from Hugging Face. The default
  `AmazonSSMManagedInstanceCore` policy is enough for SSM itself; model access does not need any
  AWS permission unless the checkpoint is private on S3.
- For a GPU instance (`g5`, `g6`, `g6e`, `p4`, `p5`), the NVIDIA driver and CUDA runtime are
  already installed (DLAMI ships them; stock AL2023 does not). The script passes `--device cuda`
  when `--device cuda` is requested and refuses to continue if `nvidia-smi` is missing.

## Find capacity before you launch an instance

Scarce GPU types (`p5.48xlarge`, `p4de.24xlarge`, sometimes `g6.48xlarge` /
`g6e.48xlarge`) frequently come back `InsufficientInstanceCapacity` in the region the operator
wants. [`scripts/reserve_capacity.py`](scripts/reserve_capacity.py) polls every region/AZ that
offers the instance type by **attempting an On-Demand Capacity Reservation** — a dry-run only
validates permissions, the real call is the only reliable capacity probe AWS offers — and the
first success **holds** the capacity for you to launch into.

Typical usage:

```bash
# wiring sanity: no capacity check, no billing
uv run --project benchmark python skills/deploy-decider/scripts/reserve_capacity.py g6.48xlarge

# live probe — stops on the first AZ with capacity and hands you the reservation id
uv run --project benchmark python skills/deploy-decider/scripts/reserve_capacity.py p5.48xlarge \
  --reserve --stop-on-first

# narrower search (only these regions) and tighter poll interval
uv run --project benchmark python skills/deploy-decider/scripts/reserve_capacity.py g6e.48xlarge \
  --reserve --regions us-east-1 us-west-2 eu-central-1 --interval 30
```

Flags: `--reserve` (actually create reservations — **billable**), `--stop-on-first` (exit after
one hit), `--interval` (seconds between rounds, default 60), `--count` (instances per
reservation), `--regions` (override auto-detected list), `--workers` (parallel AZ probes).

Billing and cleanup:

- The moment a reservation becomes `active` it is **billed at the On-Demand rate**, whether you
  launch into it or not. The script prints the cancel command for every held reservation on
  exit; run it as soon as you've launched (or decided not to). The reservation will keep
  billing silently otherwise.
- Launching an instance into a held reservation: pass
  `--capacity-reservation-specification 'CapacityReservationTarget={CapacityReservationId=cr-…}'`
  to `aws ec2 run-instances` (or the equivalent to your launch tool), then cancel the
  reservation once the instance is `running`.
- IAM: the script needs `ec2:DescribeRegions`, `ec2:DescribeInstanceTypeOfferings`, and
  `ec2:CreateCapacityReservation`; cancellation needs `ec2:CancelCapacityReservation`.

Only use this when the normal `run-instances` path keeps failing on capacity. For an
unconstrained region/AZ, just launch directly.

## Check whether an instance is already serving

Run this first when you're not sure whether an instance already has strands-decider on it.
Choose `deploy` only if nothing is there; otherwise `swap-model` is almost always the right
call so you don't blow away the existing install.

Easiest — the skill's own `status` subcommand:

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py status \
  --account ACCOUNT_ID --region REGION --instance-id i-0123456789abcdef0
```

That prints `systemctl status strands-decider`, the redacted env file, the live `/health` body,
and the last 30 journal lines in one go. A clean "no deploy yet" instance returns
`systemctl status` with `Unit strands-decider.service could not be found.` and an empty env.

If you'd rather not run the skill's script, go straight through SSM. One-shot (no shell):

```bash
aws ssm send-command --region REGION --instance-ids i-0123456789abcdef0 \
  --document-name AWS-RunShellScript \
  --parameters 'commands=["systemctl is-active strands-decider 2>/dev/null; cat /etc/strands-decider/env 2>/dev/null; curl -sS --max-time 3 http://127.0.0.1:8000/health || true"]' \
  --query 'Command.CommandId' --output text
# then, with the CommandId from above:
aws ssm get-command-invocation --region REGION \
  --command-id <CMD_ID> --instance-id i-0123456789abcdef0 \
  --query StandardOutputContent --output text
```

Interpret the output as:

- `active` + a `/health` 200 → server is up; use `swap-model` if you want to change anything.
- `inactive` or `failed` + an env file present → service installed but not running; look at
  `journalctl -u strands-decider` for the last crash before redeploying.
- `Unit ... could not be found` + no env file → nothing deployed; `deploy` is the right call.
- Non-200 `/health` or connection refused with `active` status → the process booted but the
  endpoint isn't ready yet (model still loading), or `--host`/`--port` differs from
  `127.0.0.1:8000`. Read the env file to find the actual bind.

Interactive shell on the box if you need to poke further:

```bash
aws ssm start-session --region REGION --target i-0123456789abcdef0
# then on the instance:
systemctl status strands-decider --no-pager
journalctl -u strands-decider -n 100
```

SSM reachability is the only hard requirement for any of the above: the instance role needs
`AmazonSSMManagedInstanceCore` and the agent must be `Online` in
`aws ssm describe-instance-information`.

## Common workflows

Before any command below, confirm the account, region, and instance-id with the user.

### First deploy

Install `uv`, clone and install `strands-decider` from the upstream GitHub repo, write the
systemd unit, and start the server. Installing from git is the default because the PyPI release
lags main; set `--from-pypi` when you know the release contains what you need.

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py deploy \
  --account ACCOUNT_ID \
  --region us-west-2 \
  --instance-id i-0123456789abcdef0 \
  --model StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 \
  --device cuda
```

Useful flags:

- `--host 127.0.0.1` / `--port 8000` — bind address of the server. Keep the loopback default
  unless the operator has a plan for authenticated exposure.
- `--git-url https://github.com/<user>/strands-decider.git` — install from a fork instead of
  the upstream repo. Pair with `--git-ref <branch|tag|sha>` (default `main`) to pin a revision.
- `--from-pypi` — install the published PyPI release instead of cloning. Faster when the
  release has what you need; leaves you behind main otherwise.
- `--package-spec '<tail>'` — override everything above with a verbatim tail for
  `uv tool install`. Useful for local wheel paths or custom extras.
- `--serve-arg=--max-batch=16` (repeatable) — extra arguments appended to
  `strands-decider serve <model>`. The `=--flag` form is required; see pitfalls.
- `--yes` — skip the "you are about to change instance X" confirmation. Only pass this in
  non-interactive flows the user has pre-authorised.

After the command returns, hit the server locally on the instance:

```bash
aws ssm start-session --region us-west-2 --target i-0123456789abcdef0
# on the instance:
curl -sS http://127.0.0.1:8000/health
```

Or forward the port to your laptop (no inbound rule needed):

```bash
aws ssm start-session --region us-west-2 --target i-0123456789abcdef0 \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["8000"]}'
```

### Swap the served model (or any other serve flag)

`swap-model` merges any of the following overrides into `/etc/strands-decider/env`, restarts the
unit, and polls `/health`. Flags you omit keep their previous value; nothing is hard-coded on
the script side — anything `strands-decider serve` accepts can be driven from here:

- `--model` — new Hugging Face id or local path
- `--host` / `--port` — bind address
- `--device` — `cuda` or `cpu`
- `--serve-arg` (repeatable) — any extra flag for `strands-decider serve`. **Passing any
  `--serve-arg` replaces the current `EXTRA_ARGS` entirely.** Pass `--serve-arg ''` once to clear.

At least one override is required.

```bash
# just swap the model
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py swap-model \
  --account ACCOUNT_ID --region us-west-2 --instance-id i-0123456789abcdef0 \
  --model StrandsAgents/strands-decider-2B-qwen3.5-v1-2610

# swap model and retune serve flags in one shot
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py swap-model \
  --account ACCOUNT_ID --region us-west-2 --instance-id i-0123456789abcdef0 \
  --model StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 \
  --serve-arg=--max-batch=16 --serve-arg=--no-prefix-cache

# move the port only
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py swap-model \
  --account ACCOUNT_ID --region us-west-2 --instance-id i-0123456789abcdef0 \
  --port 8080
```

The swap:

1. Backs up the current env file to `/etc/strands-decider/env.prev` and rewrites only the
   overridden keys (others are preserved).
2. Runs `systemctl restart strands-decider`.
3. Polls `/health` on the (possibly new) `HOST:PORT` for up to 10 minutes and surfaces the first
   JSON body.

A failed swap leaves the previous `env` file in `env.prev` and the unit in whatever state
systemd left it; `status` reports the failure and the last 200 log lines. Roll back by re-running
`swap-model` with the previous values.

### Check status

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py status \
  --account ACCOUNT_ID --region us-west-2 --instance-id i-0123456789abcdef0
```

Prints `systemctl status strands-decider --no-pager`, the current `env` file (secrets redacted),
and the live `/health` response.

### Tear down

`uninstall` stops the unit, removes the systemd file, and deletes `/etc/strands-decider/`. It
does **not** terminate the EC2 instance. Always confirm the target with the user first.

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py uninstall \
  --account ACCOUNT_ID --region us-west-2 --instance-id i-0123456789abcdef0
```

## Where the pieces live on the instance

- Systemd unit: `/etc/systemd/system/strands-decider.service`
- Environment file: `/etc/strands-decider/env` (`MODEL`, `HOST`, `PORT`, `DEVICE`, `EXTRA_ARGS`)
- Previous environment on failed swap: `/etc/strands-decider/env.prev`
- `uv` binary: `/usr/local/bin/uv`
- Service user: `strands-decider` (created on first deploy; home `/var/lib/strands-decider`,
  owns the Hugging Face cache)
- Logs: `journalctl -u strands-decider`

## When not to use this skill

- SageMaker, Lambda, Lambda-GPU, or EKS deployments — use `deploy/<target>/README.md`.
- Running a benchmark against a server — use `benchmark-decider`. Benchmarks against this
  deployment use an `external` lifecycle environment with
  `endpoint: http://127.0.0.1:{port}` tunnelled through SSM.
- Provisioning a new EC2 instance. Ask the user to create one (or script it separately); this
  skill assumes the instance already exists. For securing scarce GPU capacity (e.g. a
  `g6.48xlarge` or `p5.48xlarge`) before you launch, see
  [`scripts/reserve_capacity.py`](scripts/reserve_capacity.py) — it polls regions/AZs and holds
  the first available slot as an On-Demand Capacity Reservation that you can launch into.
