"""When the Neuron backend's tests run: on a Trainium (or Inferentia) instance only.

`NEURON` is true where torch-neuronx is installed and the Neuron driver's devices exist. It
finds the package without importing it, so collecting the tests stays cheap everywhere. In CI,
on GPU hosts and on Macs it is false, and every test marked `needs_neuron` skips. On a Trn2
instance, inside the Neuron container's venv, `pytest -q -m neuron` runs only these tests.
"""

from __future__ import annotations

import glob
import importlib.util
import ipaddress
import os
import socket

import pytest

NEURON = importlib.util.find_spec("torch_neuronx") is not None and bool(glob.glob("/dev/neuron*"))
REAL = os.environ.get("STRANDS_DECIDER_TEST_CHECKPOINT")

needs_neuron = [
    pytest.mark.neuron,
    pytest.mark.skipif(
        not NEURON, reason="needs a Trainium instance (torch_neuronx and /dev/neuron*)"
    ),
]
needs_real_neuron = [
    *needs_neuron,
    pytest.mark.skipif(not REAL, reason="set STRANDS_DECIDER_TEST_CHECKPOINT"),
]


def process_tree(pid: int) -> set[int]:
    """`pid` and every process descended from it (Linux /proc)."""
    parents: dict[int, int] = {}
    for stat in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(stat) as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        parents[int(stat.split("/")[2])] = int(fields[1])
    tree, grew = {pid}, True
    while grew:
        more = {p for p, pp in parents.items() if pp in tree} - tree
        tree |= more
        grew = bool(more)
    return tree


def _address(hex_ip: str) -> str:
    raw = bytes.fromhex(hex_ip)
    if len(raw) == 4:
        return socket.inet_ntop(socket.AF_INET, raw[::-1])
    words = b"".join(raw[i : i + 4][::-1] for i in range(0, 16, 4))
    return socket.inet_ntop(socket.AF_INET6, words)


def listeners(pids: set[int]) -> list[tuple[str, int, int]]:
    """(address, port, pid) of every listening TCP socket the processes `pids` hold, from
    /proc/<pid>/fd and /proc/<pid>/net/tcp{,6} (Linux; no `ss` needed)."""
    owner: dict[int, int] = {}
    for pid in pids:
        for fd in glob.glob(f"/proc/{pid}/fd/*"):
            try:
                link = os.readlink(fd)
            except OSError:
                continue
            if link.startswith("socket:["):
                owner[int(link[8:-1])] = pid
    found = set()
    for pid in pids:
        for table in ("tcp", "tcp6"):
            try:
                with open(f"/proc/{pid}/net/{table}") as f:
                    rows = f.read().splitlines()[1:]
            except OSError:
                continue
            for row in rows:
                cols = row.split()
                if cols[3] != "0A" or int(cols[9]) not in owner:  # 0A: LISTEN
                    continue
                hex_ip, hex_port = cols[1].split(":")
                found.add((_address(hex_ip), int(hex_port, 16), owner[int(cols[9])]))
    return sorted(found)


def is_loopback(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback
