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

This skill drives [`scripts/deploy_to_ec2.py`](scripts/deploy_to_ec2.py): it targets an EC2
instance **the user already owns** and manages the server as a systemd unit
(`strands-decider.service`) over SSM — no SSH, no inbound ports to open. Use it instead of the
managed targets under [`deploy/`](../../deploy/) (SageMaker, Lambda, Lambda-GPU, EKS) when a
plain long-running HTTP server on your own instance is what you want. Read
[references/pitfalls.md](references/pitfalls.md) before debugging a failure on a new
OS/instance combination.

## Scope and safety

- The script **never creates or terminates EC2 instances**. Caller credentials need
  `ssm:SendCommand`, `ssm:GetCommandInvocation`, and `ec2:DescribeInstances` for the target.
- Default bind is `0.0.0.0:8000`, reachable on the public IP only if the SG also opens the port.
  **`/v1/systemone` has no built-in auth** — if you open the SG, restrict it to specific CIDRs
  or front the server with an auth proxy. Prefer SSM port-forwarding for ad-hoc access. Pass
  `--host 127.0.0.1` to keep it loopback-only.
- `swap-model` and `uninstall` restart or remove a running service. Confirm the target instance
  before any `uninstall`.

## Prerequisites on the target instance

- Amazon Linux 2023 or Ubuntu 22.04+ (the script installs `uv`, `python3.12`, `curl`, `tar`).
- The SSM agent is online (`aws ssm describe-instance-information` lists it as `Online`). The
  instance role needs `AmazonSSMManagedInstanceCore`.
- For a GPU instance (`g5`, `g6`, `g6e`, `p4`, `p5`), the NVIDIA driver is already installed
  (DLAMI ships it; stock AL2023 does not). The script refuses to continue on `--device cuda` if
  `nvidia-smi` is missing.
- Model access doesn't need AWS permissions unless the checkpoint is private on S3.

## Find capacity before you launch an instance

Scarce GPU types (`p5.48xlarge`, `p4de.24xlarge`, sometimes `g6.48xlarge`) frequently come back
`InsufficientInstanceCapacity`. [`scripts/reserve_capacity.py`](scripts/reserve_capacity.py)
polls every region/AZ that offers the instance type by attempting an On-Demand Capacity
Reservation — the only reliable capacity probe AWS offers — and the first success **holds** the
capacity for you to launch into.

```bash
uv run --project benchmark python skills/deploy-decider/scripts/reserve_capacity.py p5.48xlarge \
  --reserve --stop-on-first
```

**A held reservation bills at the On-Demand rate from the moment it becomes `active`**, whether
you launch into it or not. The script prints the cancel command for every held reservation on
exit — run it immediately after launching (or deciding not to). Only reach for this when direct
`run-instances` keeps failing on capacity. Full flag list via `--help`.

## Check whether an instance is already serving

Run this first when you're not sure whether an instance already has strands-decider on it —
pick `deploy` only if nothing is there, otherwise `swap-model` so you don't blow away the
existing install.

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py status \
  --account ACCOUNT_ID --region REGION --instance-id i-0123456789abcdef0
```

Prints `systemctl status`, the redacted env file, live `/health`, and the last 30 journal
lines. Interpret the output as:

- `active` + `/health` 200 → server is up; use `swap-model` to change anything.
- `inactive` / `failed` + env file present → service installed but not running; read
  `journalctl -u strands-decider` for the last crash before redeploying.
- `Unit ... could not be found` + no env file → nothing deployed; use `deploy`.
- Non-200 `/health` with `active` status → either the model is still loading or
  `--host`/`--port` differs from the default; check the env file for the actual bind.

For deeper poking, open an SSM shell: `aws ssm start-session --region REGION --target <id>`.

## Common workflows

Before any command below, confirm account, region, and instance-id with the user.

### First deploy

Install `uv`, clone `strands-decider` from GitHub, write the systemd unit, start the server.
Installing from git is the default because the PyPI release lags main; pass `--from-pypi` when
you know the release has what you need.

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py deploy \
  --account ACCOUNT_ID \
  --region us-west-2 \
  --instance-id i-0123456789abcdef0 \
  --model StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 \
  --device cuda
```

Key flags (full list via `--help`):

- `--git-url` / `--git-ref` — install from a fork or pin a revision (default upstream `main`).
- `--from-pypi` — use the published release instead of cloning.
- `--package-spec '<tail>'` — verbatim tail for `uv tool install` (local wheel, custom extras).
- `--engine vllm` — use `serve-vllm` instead of the default torch/MLX `serve` path.
- `--serve-arg=--max-batch=16` (repeatable) — extra args for `strands-decider serve`. The
  `=--flag` form is required; see pitfalls.
- `--yes` — skip the "about to change instance X" confirmation.

Reach the server from your laptop over SSM (no inbound rule needed):

```bash
aws ssm start-session --region us-west-2 --target i-0123456789abcdef0 \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["8000"]}'
```

### Swap the served model (or any other serve flag)

`swap-model` merges any of `--model`, `--host`, `--port`, `--device`, or repeatable
`--serve-arg` into `/etc/strands-decider/env`, restarts the unit, and polls `/health`. Flags
you omit keep their previous value. Passing any `--serve-arg` replaces the current
`EXTRA_ARGS` entirely; pass `--serve-arg ''` once to clear.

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
```

The swap backs up the current env to `env.prev`, rewrites only the overridden keys, restarts
the unit, and polls `/health` on the (possibly new) `HOST:PORT` for up to 10 minutes. On
failure the previous `env` is in `env.prev`; roll back by re-running `swap-model` with the old
values. Use the earlier [status check](#check-whether-an-instance-is-already-serving) to see
the result.

### Tear down

`uninstall` stops the unit, removes the systemd file, and deletes `/etc/strands-decider/`. It
does **not** terminate the EC2 instance. Always confirm the target with the user first.

```bash
uv run --project benchmark python skills/deploy-decider/scripts/deploy_to_ec2.py uninstall \
  --account ACCOUNT_ID --region us-west-2 --instance-id i-0123456789abcdef0
```

## Where the pieces live on the instance

Systemd unit `/etc/systemd/system/strands-decider.service`; env file `/etc/strands-decider/env`
(`MODEL`, `HOST`, `PORT`, `DEVICE`, `ENGINE`, `EXTRA_ARGS`) with previous-swap backup at
`env.prev`; `uv` at `/usr/local/bin/uv`; service user `strands-decider` with home
`/var/lib/strands-decider` owning the HF cache; logs via `journalctl -u strands-decider`.

## When not to use this skill

- SageMaker, Lambda, Lambda-GPU, or EKS deployments — use `deploy/<target>/README.md`.
- Running a benchmark against a server — use `benchmark-decider`. Benchmarks against this
  deployment use an `external` lifecycle environment with
  `endpoint: http://127.0.0.1:{port}` tunnelled through SSM.
- Provisioning a new EC2 instance. Ask the user to create one (or script it separately); this
  skill assumes the instance already exists. For securing scarce GPU capacity first, see the
  [Find capacity](#find-capacity-before-you-launch-an-instance) section above.
