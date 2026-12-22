# Deploy-to-EC2 pitfalls

Things that bit real deploys. Read before changing `deploy_to_ec2.py` or debugging a failure on
a new OS / instance combination.

## SSM `AWS-RunShellScript` runs under `sh`, which may be dash

`AWS-RunShellScript` writes the `commands` array to `/var/lib/amazon/ssm/.../_script.sh` and
runs it with `sh`, not `bash`. On Ubuntu and Debian `/bin/sh` is `dash`, which does **not**
support `set -o pipefail` and several other bash-only features.

Symptom: the SSM invocation goes to `Failed` within a second with

```
_script.sh: 1: set: Illegal option -o pipefail
failed to run commands: exit status 2
```

Rule: every remote script in this skill must be POSIX. Specifically:

- `set -eu` only — no `pipefail`. Where a pipeline's success really matters, replace it with a
  temp file or an explicit `|| exit`.
- No `[[ … ]]`, arrays, `declare`, `local`, process substitution, `set -o` modes.
- `${VAR:-default}`, `$(cmd)`, `case/esac`, heredocs, and `printf '%s\n'` are all portable; stick
  to those.

If you ever genuinely need bash, invoke it explicitly: `bash -s <<'EOF' … EOF` inside the
commands array.

## Triton needs `gcc` and the Python dev headers at first import on CUDA

`strands-decider[cuda]` pulls in `torch` + `triton`. Triton compiles a small `cuda_utils.c`
with `/usr/bin/gcc` and `-I/usr/include/python3.12` the first time the decoder imports it. On a
stock Ubuntu DLAMI the driver is present, but `python3.12-dev` and `build-essential` are not,
so systemd shows the service `activating (auto-restart)` and the journal has:

```
subprocess.CalledProcessError: Command '['/usr/bin/gcc', '…/triton/backends/nvidia/driver.c',
 '-I/usr/include/python3.12', …]' returned non-zero exit status 1.
ERROR:    Application startup failed. Exiting.
```

The script now installs both as part of `install_script`:

- Debian/Ubuntu: `python3.12-dev build-essential`
- Amazon Linux / RHEL family: `python3.12-devel gcc`

For a CPU-only deploy (`--device cpu`), Triton is still imported transitively — leave the dev
packages in. They are small and avoid a confusing second failure mode.

## apt debconf warnings are noise, not an error

Under SSM there is no controlling TTY, so apt-get prints:

```
debconf: unable to initialize frontend: Dialog
debconf: (TERM is not set, so the dialog frontend is not usable.)
```

on stderr and falls through to the `Teletype` frontend, which also fails but installs the
package anyway. Setting `DEBIAN_FRONTEND=noninteractive` suppresses the spam without changing
behaviour; `install_script` now sets it.

## The server's dash doesn't expand `$EXTRA_ARGS` into multiple argv

`ExecStart=/bin/sh -c '<uv-tool-bin> serve "$MODEL" --host "$HOST" --port "$PORT" --device "$DEVICE" $EXTRA_ARGS'`

`$EXTRA_ARGS` is intentionally **unquoted** so sh word-splits it into separate arguments. If you
change this to `"$EXTRA_ARGS"`, a multi-flag value (e.g. `--max-batch 16 --no-prefix-cache`)
reaches `strands-decider serve` as a single argument and typer rejects it. Keep `EXTRA_ARGS`
built with `shlex.quote`-per-arg joined by spaces, and keep the ExecStart unquoted.

## Instance role: `AmazonSSMManagedInstanceCore` is required

`describe-instance-information` only lists the instance as `Online` once the SSM agent has
registered. If it is missing or in `ConnectionLost`, the script exits before touching the box.
Attach `AmazonSSMManagedInstanceCore` to the instance profile and give it ~30s to appear.

A VPC with the account-level `BlockPublicAccess` IGW mode set to `block-bidirectional` (no
`allow-bidirectional` exclusion on the default VPC) will keep the agent offline even with the
role attached. `scripts/run_on_ec2.py` in `benchmark-decider` has a preflight for this; this
script does not provision networking, so the operator has to arrange SSM reachability before
running `deploy`.

## Request schema: `questions` is a dict, and choice uses `criteria`, not `options`

Easy to get wrong when hand-crafting a test request against the deployment:

- `questions` is a `dict[str, Question]`, keyed by the name you want in the response's
  `answers`. A top-level list fails with `{"type":"dict_type", "loc":["body","questions"]}`.
- A `ChoiceQuestion` carries its options in `criteria` (a dict of label → optional description),
  not an `options` list. A `NoulQuestion` is boolean. A `ScoreQuestion` is an ordered rubric.
- `instructions` is required on every question type.

A minimal, working body for smoke-testing the deploy:

```json
{
  "state": "The sky is blue.",
  "questions": {
    "colour": {
      "type": "choice",
      "instructions": "Pick the colour of the sky.",
      "criteria": {"blue": null, "red": null, "green": null, "yellow": null}
    }
  }
}
```

The response includes per-option probabilities and a confidence, which is what you actually want
from a smoke test — if the model loaded on the wrong device or the wrong weights, the
probabilities will be uniform and `confidence` ~= 1/N.

## PyPI releases can lag main — serve-vllm + Gemma4 on Ada needs a git install

Example that bit us: on an Ada GPU (L4) the deploy script installed PyPI `strands-decider==0.5.0`
with the `[vllm]` extra, vLLM selected `TRITON_ATTN` for Gemma4's heterogeneous head dims
(`FA4 not available, forcing TRITON_ATTN`), and the plugin raised:

```
ValueError: strands-decider: attention layers [...] are not on FLASH_ATTN, which runs the prefix_bidir mask
```

The repo's `src/strands_decider/vllm/attention.py` already accepts both `FLASH_ATTN` and
`TRITON_ATTN`; the PyPI build was behind. The script now installs from git by default — pass
`--from-pypi` only when you've confirmed the release carries the code you need. For an unreleased
branch, pass `--git-url https://github.com/<user>/strands-decider.git --git-ref <branch>`.

If you see a vLLM / Gemma backend error after `--from-pypi`, flip back to the git install and
`--reinstall`.

## `--serve-arg` values that start with `--` need the `=` form

argparse treats the next token after `--serve-arg` as its value *unless* that token starts with
`-`, in which case it reports "expected one argument" and bails out. Pass serve flags with the
equals form:

```bash
# wrong — argparse rejects the second token
--serve-arg --max-batch=16 --serve-arg --no-prefix-cache

# right
--serve-arg=--max-batch=16 --serve-arg=--no-prefix-cache
```

This applies to `deploy` as well as `swap-model`.

## Model load is a cold restart, not a warm swap

`swap-model` runs `systemctl restart strands-decider`: the running process is killed, the new
one re-reads weights from the HF cache (or re-downloads on cache miss) and re-initialises CUDA.
In-flight requests are dropped and the port is unbound during the restart.

For a 2B checkpoint on L4 the full "restart → `/health` 200" window is on the order of
30-120 s warm, longer on a cold HF cache. The health-poll timeout is 10 minutes; raise it only
if you understand which step is slow (download? mmap? first forward?). If you need zero-downtime
model swaps, this is the wrong tool — stand up two units on different ports behind a reverse
proxy.
