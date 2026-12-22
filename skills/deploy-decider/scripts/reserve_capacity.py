#!/usr/bin/env python3
"""
Poll AWS regions/AZs for a given EC2 instance type's capacity by attempting
On-Demand Capacity Reservations. First success HOLDS the capacity
(billed at On-Demand rate) until you cancel it or launch into it.

Usage:
    python reserve_capacity.py g6.48xlarge                        # dry-run
    python reserve_capacity.py g6.48xlarge --reserve              # live
    python reserve_capacity.py p5.48xlarge --reserve --stop-on-first
    python reserve_capacity.py g6.12xlarge --reserve --interval 30 --count 2

Env:
    AWS credentials via usual chain (env vars, ~/.aws/*, SSO, etc.).

Notes:
    - Capacity Reservations are billed at On-Demand rates as soon as they're
      'active', whether you launch into them or not. CANCEL promptly if unused.
    - --reserve creates real, billable resources. Dry-run mode only probes
      permissions (it CANNOT detect capacity -- AWS dry-run skips capacity
      checks). So dry-run is for wiring sanity only.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

BOTO_CONFIG = Config(
    retries={"max_attempts": 2, "mode": "standard"}, connect_timeout=5, read_timeout=15
)


@dataclass
class Attempt:
    region: str
    az: str
    ok: bool
    detail: str
    reservation_id: str | None = None


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def regions_offering(instance_type: str) -> list[str]:
    """Regions where the instance type is offered at all (not capacity)."""
    ec2 = boto3.client("ec2", region_name="us-east-1", config=BOTO_CONFIG)
    all_regions = [r["RegionName"] for r in ec2.describe_regions(AllRegions=False)["Regions"]]
    offered: list[str] = []
    family = instance_type.split(".")[0]  # e.g. "g6"
    for region in all_regions:
        client = boto3.client("ec2", region_name=region, config=BOTO_CONFIG)
        try:
            resp = client.describe_instance_type_offerings(
                LocationType="region",
                Filters=[{"Name": "instance-type", "Values": [instance_type]}],
            )
            if resp["InstanceTypeOfferings"]:
                offered.append(region)
                continue
            # Some regions only list by family availability; fall back to family check
            resp = client.describe_instance_type_offerings(
                LocationType="region",
                Filters=[{"Name": "instance-type", "Values": [f"{family}.*"]}],
            )
            if resp["InstanceTypeOfferings"]:
                # Family exists but specific size may still be added later; skip.
                pass
        except ClientError as e:
            print(f"[{ts()}] {region}: describe failed ({e.response['Error']['Code']}), skipping")
    return sorted(offered)


def azs_for(region: str, instance_type: str) -> list[str]:
    client = boto3.client("ec2", region_name=region, config=BOTO_CONFIG)
    try:
        resp = client.describe_instance_type_offerings(
            LocationType="availability-zone",
            Filters=[{"Name": "instance-type", "Values": [instance_type]}],
        )
        return sorted(o["Location"] for o in resp["InstanceTypeOfferings"])
    except ClientError:
        return []


def try_reserve(region: str, az: str, instance_type: str, count: int, reserve: bool) -> Attempt:
    client = boto3.client("ec2", region_name=region, config=BOTO_CONFIG)
    kwargs = dict(
        InstanceType=instance_type,
        InstancePlatform="Linux/UNIX",
        AvailabilityZone=az,
        InstanceCount=count,
        EndDateType="unlimited",
        InstanceMatchCriteria="open",
        Tenancy="default",
    )
    if not reserve:
        kwargs["DryRun"] = True
    try:
        resp = client.create_capacity_reservation(**kwargs)
        cr = resp["CapacityReservation"]
        return Attempt(
            region,
            az,
            True,
            f"reserved id={cr['CapacityReservationId']} state={cr['State']}",
            cr["CapacityReservationId"],
        )
    except ClientError as e:
        code = e.response["Error"]["Code"]
        msg = e.response["Error"]["Message"]
        if code == "DryRunOperation":
            return Attempt(region, az, True, "dry-run ok (permissions only; capacity NOT verified)")
        if code == "InsufficientInstanceCapacity":
            return Attempt(region, az, False, "no capacity")
        return Attempt(region, az, False, f"{code}: {msg}")


def poll_round(
    targets: list[tuple[str, str]], instance_type: str, count: int, reserve: bool, workers: int
) -> list[Attempt]:
    results: list[Attempt] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(try_reserve, r, az, instance_type, count, reserve): (r, az)
            for r, az in targets
        }
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("instance_type", help="EC2 instance type, e.g. g6.48xlarge, p5.48xlarge")
    ap.add_argument("--count", type=int, default=1, help="instances per reservation")
    ap.add_argument("--interval", type=int, default=60, help="seconds between poll rounds")
    ap.add_argument(
        "--reserve", action="store_true", help="ACTUALLY create reservations (billable)"
    )
    ap.add_argument(
        "--stop-on-first", action="store_true", help="exit after first successful reservation"
    )
    ap.add_argument("--regions", nargs="*", help="override auto-detected regions")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    if not args.reserve:
        print("** DRY-RUN MODE ** -- will NOT create reservations.")
        print("   Note: dry-run only validates permissions; it does NOT detect capacity.")
        print("   Re-run with --reserve to actually probe (and hold) capacity.\n")
    else:
        print("!! LIVE MODE !! -- successful reservations are BILLABLE until cancelled.")
        print(
            "   Cancel with:  aws ec2 cancel-capacity-reservation --region <r> --capacity-reservation-id <id>\n"
        )

    print(f"[{ts()}] discovering regions offering {args.instance_type}...")
    regions = args.regions or regions_offering(args.instance_type)
    if not regions:
        print("No regions offer that instance type.")
        return 1
    print(f"[{ts()}] regions: {', '.join(regions)}")

    print(f"[{ts()}] discovering AZs per region...")
    targets: list[tuple[str, str]] = []
    for r in regions:
        for az in azs_for(r, args.instance_type):
            targets.append((r, az))
    print(f"[{ts()}] {len(targets)} region/AZ targets\n")

    stop = {"flag": False}

    def handler(signum, frame):
        print(f"\n[{ts()}] interrupted, exiting.")
        stop["flag"] = True

    signal.signal(signal.SIGINT, handler)

    held: list[Attempt] = []
    round_num = 0
    while not stop["flag"]:
        round_num += 1
        print(f"[{ts()}] === round {round_num} ===")
        results = poll_round(targets, args.instance_type, args.count, args.reserve, args.workers)
        results.sort(key=lambda a: (not a.ok, a.region, a.az))
        for a in results:
            marker = "OK " if a.ok else "-- "
            print(f"  {marker}{a.region:<15} {a.az:<18} {a.detail}")
            if a.ok and a.reservation_id:
                held.append(a)

        if held and args.stop_on_first:
            break
        if stop["flag"]:
            break

        print(f"[{ts()}] sleeping {args.interval}s (Ctrl-C to stop)\n")
        for _ in range(args.interval):
            if stop["flag"]:
                break
            time.sleep(1)

    if held:
        print("\nHELD CAPACITY:")
        for a in held:
            print(f"  {a.region} {a.az} -> {a.reservation_id}")
        print("\nCancel unused reservations promptly:")
        for a in held:
            print(
                f"  aws ec2 cancel-capacity-reservation --region {a.region} --capacity-reservation-id {a.reservation_id}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
