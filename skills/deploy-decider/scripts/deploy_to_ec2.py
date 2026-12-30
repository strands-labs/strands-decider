"""Deploy and manage `strands-decider serve` on an existing EC2 instance over SSM.

Four subcommands:

* ``deploy``      — install uv + strands-decider, write a systemd unit, start it, verify /health.
* ``swap-model``  — rewrite the environment file with a new MODEL, restart, verify /health.
* ``status``      — print ``systemctl status``, the (redacted) env file and the live /health body.
* ``uninstall``   — stop the service, remove the unit and config. Does NOT terminate the instance.

The script never creates or terminates EC2 instances. Every remote step runs through
``AWS-RunShellScript``, so no inbound ports are opened and no SSH key is needed.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
from typing import Any

import boto3
from botocore.exceptions import ClientError

TERMINAL = {"Success", "Cancelled", "TimedOut", "Failed", "Cancelling"}
ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")

UNIT_PATH = "/etc/systemd/system/strands-decider.service"
ENV_DIR = "/etc/strands-decider"
ENV_PATH = f"{ENV_DIR}/env"
ENV_PREV_PATH = f"{ENV_DIR}/env.prev"
SERVICE_USER = "strands-decider"
SERVICE_HOME = "/var/lib/strands-decider"
UV_PATH = "/usr/local/bin/uv"
SERVICE_NAME = "strands-decider"
UV_TOOL_BIN = f"{SERVICE_HOME}/.local/bin/strands-decider"

# systemd unit: explicit PATH so the service finds uv-installed binaries without the user's shell.
SERVICE_UNIT = f"""[Unit]
Description=Strands Decider HTTP server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User={SERVICE_USER}
Group={SERVICE_USER}
EnvironmentFile={ENV_PATH}
Environment=HF_HOME={SERVICE_HOME}/.cache/huggingface
Environment=PATH={SERVICE_HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin
WorkingDirectory={SERVICE_HOME}
ExecStart=/bin/sh -c 'if [ "${{ENGINE:-default}}" = "vllm" ]; then exec {UV_TOOL_BIN} serve-vllm "$MODEL" --host "$HOST" --port "$PORT" $EXTRA_ARGS; else exec {UV_TOOL_BIN} serve "$MODEL" --host "$HOST" --port "$PORT" --device "$DEVICE" $EXTRA_ARGS; fi'
Restart=on-failure
RestartSec=5
TimeoutStartSec=600
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--account", required=True, help="expected AWS account id")
        sp.add_argument("--region", required=True, help="region the instance lives in")
        sp.add_argument("--instance-id", required=True, help="target EC2 instance id")
        sp.add_argument(
            "--command-timeout-seconds",
            type=int,
            default=1800,
            help="SSM command timeout (default: 1800)",
        )
        sp.add_argument("--yes", action="store_true", help="skip interactive confirmations")

    deploy = sub.add_parser("deploy", help="install and start the server")
    common(deploy)
    deploy.add_argument("--model", required=True, help="Hugging Face model id or local path")
    deploy.add_argument(
        "--host",
        default="0.0.0.0",
        help=(
            "bind host. Default 0.0.0.0 makes the server reachable on any attached interface, "
            "including the instance's public IP IF the security group also opens the port. "
            "The server has no built-in auth on /v1/systemone — restrict the SG to specific "
            "CIDRs, or front it with an authenticated proxy, before relying on this."
        ),
    )
    deploy.add_argument("--port", type=int, default=8000)
    deploy.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="serve device for the default engine; ignored when --engine=vllm",
    )
    deploy.add_argument(
        "--engine",
        default="default",
        choices=["default", "vllm"],
        help=(
            "which serve command to run. 'default' = `strands-decider serve` (torch/MLX/CPU); "
            "'vllm' = `strands-decider serve-vllm`, Linux + NVIDIA only, needs the [vllm] extra"
        ),
    )
    deploy.add_argument(
        "--git-url",
        default="https://github.com/strands-agents/strands-decider.git",
        help=(
            "Git URL to install strands-decider from. The default clones the upstream repo; "
            "point at a fork (e.g. https://github.com/<user>/strands-decider.git) to test an "
            "unmerged branch. Ignored when --package-spec is set."
        ),
    )
    deploy.add_argument(
        "--git-ref",
        default="main",
        help="Git ref (branch, tag, or commit SHA) to install. Ignored when --package-spec is set.",
    )
    deploy.add_argument(
        "--from-pypi",
        action="store_true",
        help=(
            "Install the published PyPI release instead of cloning from --git-url. Faster but "
            "may be behind main; use when the features you need are already in a release."
        ),
    )
    deploy.add_argument(
        "--package-spec",
        default=None,
        help=(
            "Full argument tail for `uv tool install`, overriding --git-url/--git-ref/--from-pypi. "
            "Use for anything the other flags cannot express, e.g. a local wheel path or a custom "
            "extras set."
        ),
    )
    deploy.add_argument(
        "--serve-arg",
        action="append",
        default=[],
        help="extra argument appended to `strands-decider serve <model>` (repeatable)",
    )
    deploy.add_argument(
        "--reinstall",
        action="store_true",
        help="re-run `uv tool install --force` even if the binary is already present",
    )

    swap = sub.add_parser(
        "swap-model",
        help="change the running serve configuration (model and/or serve flags)",
    )
    common(swap)
    swap.add_argument("--model", default=None, help="new Hugging Face model id or local path")
    swap.add_argument("--host", default=None, help="override the bind host")
    swap.add_argument("--port", type=int, default=None, help="override the bind port")
    swap.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="override the serve device",
    )
    swap.add_argument(
        "--serve-arg",
        action="append",
        default=None,
        help=(
            "extra argument for `strands-decider serve` (repeatable). "
            "Any use REPLACES the current EXTRA_ARGS; omit to preserve. "
            "Pass --serve-arg '' once to clear."
        ),
    )

    status = sub.add_parser("status", help="show service status, env file and /health")
    common(status)

    uninstall = sub.add_parser("uninstall", help="stop the service and remove config")
    common(uninstall)

    return parser.parse_args()


def confirm(args: argparse.Namespace, action: str) -> None:
    if args.yes:
        return
    prompt = (
        f"\nAbout to {action} on {args.instance_id} "
        f"(account {args.account}, region {args.region}).\nContinue? [y/N] "
    )
    answer = input(prompt).strip().lower()
    if answer not in {"y", "yes"}:
        raise SystemExit("aborted by operator")


def verify_identity(session: boto3.Session, account: str) -> None:
    identity = session.client("sts").get_caller_identity()
    if identity["Account"] != account:
        raise SystemExit(f"refusing to act on {identity['Account']}; --account expected {account}")


def verify_instance(session: boto3.Session, instance_id: str) -> None:
    ec2 = session.client("ec2")
    try:
        reservations = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"]
    except ClientError as error:
        raise SystemExit(f"describe-instances failed: {error}") from error
    if not reservations or not reservations[0]["Instances"]:
        raise SystemExit(f"instance {instance_id} not found in this region")
    state = reservations[0]["Instances"][0]["State"]["Name"]
    if state != "running":
        raise SystemExit(f"instance {instance_id} is {state}, not running")

    ssm = session.client("ssm")
    info = ssm.describe_instance_information(
        Filters=[{"Key": "InstanceIds", "Values": [instance_id]}]
    )["InstanceInformationList"]
    if not info or info[0]["PingStatus"] != "Online":
        raise SystemExit(
            f"instance {instance_id} is not Online in SSM; check the agent and the "
            "attached instance-profile role (AmazonSSMManagedInstanceCore)."
        )


def run_remote(
    ssm: Any,
    instance_id: str,
    script: str,
    *,
    timeout_seconds: int,
    comment: str,
    allow_failure: bool = False,
) -> dict[str, Any]:
    """Run ``script`` under AWS-RunShellScript, wait for a terminal state, return the invocation.

    Raises SystemExit on non-Success unless ``allow_failure`` is set; always prints the output.
    """
    command_id = ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        TimeoutSeconds=timeout_seconds,
        Parameters={"commands": [script]},
        Comment=comment,
    )["Command"]["CommandId"]
    print(f"ssm command {command_id}: {comment}", flush=True)

    deadline = time.monotonic() + timeout_seconds + 60
    last_status: str | None = None
    while True:
        try:
            result = ssm.get_command_invocation(
                CommandId=command_id,
                InstanceId=instance_id,
            )
        except ssm.exceptions.InvocationDoesNotExist:
            time.sleep(2)
            continue
        if result["Status"] != last_status:
            print(f"  status: {result['Status']}", flush=True)
            last_status = result["Status"]
        if result["Status"] in TERMINAL:
            break
        if time.monotonic() > deadline:
            raise SystemExit(f"ssm command {command_id} did not finish within timeout")
        time.sleep(5)

    stdout = ANSI_ESCAPE.sub("", result.get("StandardOutputContent", ""))
    stderr = ANSI_ESCAPE.sub("", result.get("StandardErrorContent", ""))
    if stdout:
        print(stdout, flush=True)
    if stderr:
        print(stderr, file=sys.stderr, flush=True)
    if result["Status"] != "Success" and not allow_failure:
        raise SystemExit(f"remote command failed ({result['Status']}); see output above")
    return result


def install_script(
    *,
    install_args: list[str],
    device: str,
    reinstall: bool,
) -> str:
    """Install prerequisites, uv, and the strands-decider CLI into the service user's tool dir."""
    force_flag = "--force" if reinstall else ""
    force_pred = "true" if reinstall else "false"
    gpu_check = ""
    if device == "cuda":
        gpu_check = (
            "if ! command -v nvidia-smi >/dev/null; then\n"
            "  echo 'nvidia-smi not found; --device cuda requires an NVIDIA driver' >&2\n"
            "  exit 1\n"
            "fi\n"
            "nvidia-smi | head -n 20\n"
        )
    install_tail = " ".join(shlex.quote(a) for a in install_args)
    # Shell braces are literal; f-string substitutions below are the only `{...}` placeholders.
    return f"""set -eu

if [ -r /etc/os-release ]; then . /etc/os-release; fi
case "$(. /etc/os-release 2>/dev/null; echo "${{ID:-unknown}}")" in
  amzn|rhel|fedora|rocky|almalinux)
    # python3.12-devel + gcc are required by Triton's startup JIT on CUDA
    # (compiles cuda_utils.c at first import with -I/usr/include/python3.12).
    # git is required when installing from a git+ URL.
    dnf install -y curl tar gzip git python3.12 python3.12-devel gcc shadow-utils >/dev/null
    ;;
  ubuntu|debian)
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y
    apt-get install -y curl tar gzip git python3.12 python3.12-dev build-essential >/dev/null
    ;;
  *)
    echo "unsupported OS" >&2
    exit 1
    ;;
esac

{gpu_check}

if ! id {SERVICE_USER} >/dev/null 2>&1; then
  useradd --system --home-dir {SERVICE_HOME} --create-home --shell /usr/sbin/nologin {SERVICE_USER}
fi
install -d -o {SERVICE_USER} -g {SERVICE_USER} -m 0755 {SERVICE_HOME}
install -d -o {SERVICE_USER} -g {SERVICE_USER} -m 0755 {SERVICE_HOME}/.cache
install -d -o {SERVICE_USER} -g {SERVICE_USER} -m 0755 {SERVICE_HOME}/.cache/huggingface

if ! [ -x {UV_PATH} ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi

if {force_pred} || ! [ -x {UV_TOOL_BIN} ]; then
  sudo -u {SERVICE_USER} env HOME={SERVICE_HOME} {UV_PATH} tool install {force_flag} --python python3.12 {install_tail}
fi

install -d -m 0755 {ENV_DIR}
"""


def write_env_and_unit_script(
    *,
    model: str,
    host: str,
    port: int,
    device: str,
    engine: str,
    extra_args: list[str],
) -> str:
    """Write the env file and systemd unit, reload the daemon, enable and start the service."""
    extra = " ".join(shlex.quote(a) for a in extra_args)
    env_body = (
        f"MODEL={shlex.quote(model)}\n"
        f"HOST={shlex.quote(host)}\n"
        f"PORT={port}\n"
        f"DEVICE={shlex.quote(device)}\n"
        f"ENGINE={shlex.quote(engine)}\n"
        f"EXTRA_ARGS={shlex.quote(extra)}\n"
    )
    return f"""set -eu
cat > {ENV_PATH} <<'ENV_EOF'
{env_body}ENV_EOF
chmod 0644 {ENV_PATH}

cat > {UNIT_PATH} <<'UNIT_EOF'
{SERVICE_UNIT}UNIT_EOF
chmod 0644 {UNIT_PATH}

systemctl daemon-reload
systemctl enable {SERVICE_NAME} >/dev/null
systemctl restart {SERVICE_NAME}
"""


def wait_for_health_script(*, timeout_seconds: int = 600) -> str:
    """Poll /health until it returns 200 or the timeout elapses.

    HOST and PORT come from the env file on the instance, so this stays correct after a
    swap that changed either.
    """
    return f"""set -u
if [ -f {ENV_PATH} ]; then . {ENV_PATH}; fi
HOST="${{HOST:-127.0.0.1}}"
PORT="${{PORT:-8000}}"
url="http://$HOST:$PORT/health"
deadline=$(( $(date +%s) + {timeout_seconds} ))
last=""
while [ "$(date +%s)" -lt "$deadline" ]; do
  if out=$(curl -sS --max-time 5 -w '\\n%{{http_code}}' "$url" 2>&1); then
    code=$(printf '%s\\n' "$out" | tail -n 1)
    body=$(printf '%s\\n' "$out" | sed '$d')
    last="$body"
    if [ "$code" = "200" ]; then
      printf '%s\\n' "$body"
      exit 0
    fi
  fi
  sleep 3
done
echo "health check did not return 200 within {timeout_seconds}s at $url" >&2
echo "last response:" >&2
printf '%s\\n' "$last" >&2
echo "--- last 200 lines of journal ---" >&2
journalctl -u {SERVICE_NAME} -n 200 --no-pager >&2 || true
exit 1
"""


def swap_script(*, overrides_quoted: dict[str, str]) -> str:
    """Merge ``overrides_quoted`` (KEY → already-shell-quoted VALUE) into the env file.

    Values are written verbatim — the caller is responsible for quoting them so the env
    file parses correctly when systemd sources it.
    """
    overrides_json = json.dumps(overrides_quoted)
    return f"""set -eu
if ! [ -f {ENV_PATH} ]; then
  echo "{ENV_PATH} missing; deploy first" >&2
  exit 1
fi
cp {ENV_PATH} {ENV_PREV_PATH}
python3 - <<'PY'
import json
overrides = json.loads({overrides_json!r})
path = {ENV_PATH!r}
current = {{}}
order = []
with open(path) as handle:
    for raw in handle:
        line = raw.rstrip("\\n")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key not in current:
            order.append(key)
        current[key] = value
for key, value in overrides.items():
    if key not in current:
        order.append(key)
    current[key] = value
with open(path, "w") as handle:
    for key in order:
        handle.write(f"{{key}}={{current[key]}}\\n")
PY
chmod 0644 {ENV_PATH}
systemctl restart {SERVICE_NAME}
"""


def status_script(*, host: str = "127.0.0.1", port: int = 8000) -> str:
    """Return redacted env, systemd status, and the current /health response (if reachable).

    Discovers the actual HOST/PORT from the env file when it exists; the args are a fallback.
    """
    return f"""set +e
echo '=== systemctl status ==='
systemctl status {SERVICE_NAME} --no-pager
echo
echo '=== {ENV_PATH} ==='
if [ -f {ENV_PATH} ]; then
  sed -E 's/(TOKEN|KEY|SECRET)=.*/\\1=<redacted>/i' {ENV_PATH}
  . {ENV_PATH}
else
  echo '(missing)'
fi
HOST="${{HOST:-{host}}}"
PORT="${{PORT:-{port}}}"
echo
echo "=== GET http://$HOST:$PORT/health ==="
curl -sS --max-time 5 "http://$HOST:$PORT/health" || echo '(unreachable)'
echo
echo '=== last 30 journal lines ==='
journalctl -u {SERVICE_NAME} -n 30 --no-pager || true
"""


def uninstall_script() -> str:
    """Stop and disable the unit, remove the unit file, env dir and systemd state."""
    return f"""set +e
systemctl stop {SERVICE_NAME}
systemctl disable {SERVICE_NAME}
rm -f {UNIT_PATH}
rm -rf {ENV_DIR}
systemctl daemon-reload
systemctl reset-failed {SERVICE_NAME} 2>/dev/null || true
echo 'strands-decider uninstalled (instance left running)'
"""


def resolve_extras(engine: str, device: str) -> str:
    """The extras tag for the `strands-decider` project in the chosen engine/device combo."""
    if engine == "vllm":
        return "[vllm]"
    if device == "cuda":
        return "[cuda]"
    return ""


def resolve_install_args(
    *,
    package_spec: str | None,
    from_pypi: bool,
    git_url: str,
    git_ref: str,
    engine: str,
    device: str,
) -> list[str]:
    """Return the tail argv for `uv tool install`.

    Precedence: --package-spec > --from-pypi > git (default). The git path uses the PEP 508
    direct-URL form ``name[extras] @ git+<url>@<ref>`` as a single argument; uv's ``--from``
    rejects a mismatched name in the install request, so inline is simpler.
    """
    if package_spec:
        return shlex.split(package_spec)
    extras = resolve_extras(engine, device)
    if from_pypi:
        return [f"strands-decider{extras}"]
    return [f"strands-decider{extras} @ git+{git_url}@{git_ref}"]


def cmd_deploy(args: argparse.Namespace, session: boto3.Session) -> int:
    verify_identity(session, args.account)
    verify_instance(session, args.instance_id)
    confirm(args, f"install strands-decider ({args.model}) and start the systemd unit")

    ssm = session.client("ssm")
    # vLLM is Linux + CUDA only; the [vllm] extra's env marker already enforces that in pip,
    # but refusing early produces a clearer error than a cryptic ModuleNotFoundError at startup.
    device_for_install = args.device
    if args.engine == "vllm":
        device_for_install = "cuda"  # install still needs the gcc/dev-headers path
    install_args = resolve_install_args(
        package_spec=args.package_spec,
        from_pypi=args.from_pypi,
        git_url=args.git_url,
        git_ref=args.git_ref,
        engine=args.engine,
        device=args.device,
    )
    if args.package_spec:
        source_label = f"custom: {args.package_spec}"
    elif args.from_pypi:
        source_label = f"pypi: strands-decider{resolve_extras(args.engine, args.device)}"
    else:
        source_label = f"git: {args.git_url}@{args.git_ref} [{resolve_extras(args.engine, args.device) or 'no extras'}]"
    print(f"engine:       {args.engine}", flush=True)
    print(f"source:       {source_label}", flush=True)
    print(f"model:        {args.model}", flush=True)
    print(f"bind:         {args.host}:{args.port}", flush=True)
    print(f"device:       {args.device}", flush=True)
    if args.serve_arg:
        print(f"extra args:   {' '.join(args.serve_arg)}", flush=True)

    run_remote(
        ssm,
        args.instance_id,
        install_script(
            install_args=install_args,
            device=device_for_install,
            reinstall=args.reinstall,
        ),
        timeout_seconds=args.command_timeout_seconds,
        comment="install uv + strands-decider",
    )
    run_remote(
        ssm,
        args.instance_id,
        write_env_and_unit_script(
            model=args.model,
            host=args.host,
            port=args.port,
            device=args.device,
            engine=args.engine,
            extra_args=args.serve_arg,
        ),
        timeout_seconds=300,
        comment="write systemd unit and env, start service",
    )
    run_remote(
        ssm,
        args.instance_id,
        wait_for_health_script(),
        timeout_seconds=720,
        comment="wait for /health 200",
    )
    print(
        "\ndeploy complete. Reach the server with:\n"
        f"  aws ssm start-session --region {args.region} --target {args.instance_id} \\\n"
        "    --document-name AWS-StartPortForwardingSession \\\n"
        f'    --parameters \'{{"portNumber":["{args.port}"],"localPortNumber":["{args.port}"]}}\'',
        flush=True,
    )
    return 0


def cmd_swap(args: argparse.Namespace, session: boto3.Session) -> int:
    # Build (summary_value, env_value) pairs: summary is for the operator; env_value is
    # the exact token written to the env file (shell-quoted where needed).
    plain: dict[str, str] = {}
    quoted: dict[str, str] = {}

    def set_override(key: str, value: str, *, quote: bool) -> None:
        plain[key] = value
        quoted[key] = shlex.quote(value) if quote else value

    if args.model is not None:
        set_override("MODEL", args.model, quote=True)
    if args.host is not None:
        set_override("HOST", args.host, quote=True)
    if args.port is not None:
        set_override("PORT", str(args.port), quote=False)
    if args.device is not None:
        set_override("DEVICE", args.device, quote=True)
    if args.serve_arg is not None:
        joined = " ".join(shlex.quote(a) for a in args.serve_arg if a)
        # EXTRA_ARGS is sourced by sh then word-split in ExecStart; quote the whole blob.
        plain["EXTRA_ARGS"] = joined
        quoted["EXTRA_ARGS"] = shlex.quote(joined)
    if not plain:
        raise SystemExit(
            "swap-model needs at least one of --model, --host, --port, --device, --serve-arg"
        )

    verify_identity(session, args.account)
    verify_instance(session, args.instance_id)
    summary = ", ".join(f"{k}={v!r}" for k, v in plain.items())
    confirm(args, f"restart strands-decider with {summary}")

    ssm = session.client("ssm")
    run_remote(
        ssm,
        args.instance_id,
        swap_script(overrides_quoted=quoted),
        timeout_seconds=120,
        comment=f"swap: {summary}",
    )
    run_remote(
        ssm,
        args.instance_id,
        wait_for_health_script(),
        timeout_seconds=720,
        comment="wait for /health 200",
    )
    return 0


def cmd_status(args: argparse.Namespace, session: boto3.Session) -> int:
    verify_identity(session, args.account)
    verify_instance(session, args.instance_id)
    ssm = session.client("ssm")
    run_remote(
        ssm,
        args.instance_id,
        status_script(),
        timeout_seconds=60,
        comment="status",
        allow_failure=True,
    )
    return 0


def cmd_uninstall(args: argparse.Namespace, session: boto3.Session) -> int:
    verify_identity(session, args.account)
    verify_instance(session, args.instance_id)
    # Always prompt even with --yes: uninstall is destructive. The operator can still
    # pre-approve by setting --yes AND answering 'y', but the second confirmation
    # keeps a scripted misuse from quietly tearing down a service.
    print(
        f"\nUNINSTALL will stop and remove the strands-decider service on "
        f"{args.instance_id} (account {args.account}, region {args.region}).",
        flush=True,
    )
    answer = input("Type the instance id to confirm: ").strip()
    if answer != args.instance_id:
        raise SystemExit("aborted (instance id did not match)")

    ssm = session.client("ssm")
    run_remote(
        ssm,
        args.instance_id,
        uninstall_script(),
        timeout_seconds=120,
        comment="uninstall strands-decider",
    )
    return 0


def main() -> int:
    args = parse_args()
    session = boto3.Session(region_name=args.region)
    if args.command == "deploy":
        return cmd_deploy(args, session)
    if args.command == "swap-model":
        return cmd_swap(args, session)
    if args.command == "status":
        return cmd_status(args, session)
    if args.command == "uninstall":
        return cmd_uninstall(args, session)
    raise AssertionError(f"unreachable subcommand: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
