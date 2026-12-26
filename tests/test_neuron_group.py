"""The Neuron workers' process group opens no socket beyond loopback. Host-only: two ranks join
through `neuron_model.join_group`, the same file store as on a Trainium instance, with the
gloo backend on the CPU in place of the neuron one, and run an all-reduce."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from neuron_support import is_loopback, listeners, process_tree

pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")

_RANK = """
import sys
import torch
import torch.distributed as dist
from strands_decider.backends.neuron_model import join_group
rank, world, store = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
join_group(rank, world, store, backend="gloo")
t = torch.ones(1)
dist.all_reduce(t)
print(int(t.item()), flush=True)
sys.stdin.read()
dist.destroy_process_group()
"""


def test_the_ranks_listen_on_loopback_only(tmp_path) -> None:
    world = 2
    # gloo's own connections on loopback (with a file store, gloo would otherwise listen on the
    # host's address). The neuron process group has no gloo backend, so this leaves the
    # rendezvous as the only other socket a rank could open.
    env = {**os.environ, "GLOO_SOCKET_IFNAME": "lo"}
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", _RANK, str(r), str(world), str(tmp_path / "store")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        for r in range(world)
    ]
    try:
        assert [p.stdout.readline().strip() for p in ranks] == [str(world)] * world
        found = listeners(set().union(*(process_tree(p.pid) for p in ranks)))
    finally:
        for p in ranks:
            p.stdin.close()
        for p in ranks:
            p.wait(timeout=60)
    assert not [x for x in found if not is_loopback(x[0])], found


def test_the_check_finds_listeners_and_tells_loopback_apart() -> None:
    """The check above can fail: it finds this process's listening sockets (opened on loopback
    here, so that the test exposes nothing), and an any-address or interface bind is not
    loopback."""
    import socket

    with socket.socket() as s4, socket.socket(socket.AF_INET6) as s6:
        s4.bind(("127.0.0.1", 0))
        s6.bind(("::1", 0))
        s4.listen()
        s6.listen()
        want = {("127.0.0.1", s4.getsockname()[1]), ("::1", s6.getsockname()[1])}
        found = {(a, port) for a, port, pid in listeners({os.getpid()}) if pid == os.getpid()}
    assert want <= found, found
    for address in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        assert is_loopback(address), address
    for address in ("0.0.0.0", "::", "192.0.2.10", "::ffff:192.0.2.10"):
        assert not is_loopback(address), address
