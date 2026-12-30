"""A request that fails on the Neuron ranks fails alone if every rank leaves it; if one rank leaves
the others blocked in it, the backend shuts down. Host-only: the backend and `worker_main` are the
real ones, with a stub in place of `Rank`. In the first tests each rank is a thread and its passes do
what the state's first token says; in the later ones it is a process, and its passes run real
collectives (gloo, on loopback)."""

from __future__ import annotations

import json
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from core_support import decision_config_fixture

pytest.importorskip("torch")
pytest.importorskip("transformers")

from strands_decider.backends import neuron, neuron_model

TP = 4
LOOPBACK = "lo0" if sys.platform == "darwin" else "lo"
FAIL_ALL, FAIL_ONE, FAIL_LATE, HANG = 1, 2, 3, 4  # any other token: a good pass
SLOW = TP - 1  # the rank that fails alone or fails late


class _Rank:
    fail_start: tuple[int, ...] = ()
    on_neuron = False
    hang_over: threading.Event

    def __init__(self, path, world, rank, opts):
        if rank in self.fail_start:
            raise RuntimeError(f"no NeuronCore for rank {rank}")
        self.rank, self.compile_s, self.rope_md5 = rank, {}, ""

    def forward(self, batch):
        kind = int(batch["ids"][0])
        if kind == FAIL_ALL:
            raise RuntimeError(f"cannot compile state {batch['ids'][:2].tolist()}")
        if kind == FAIL_ONE and self.rank == SLOW:
            raise RuntimeError(f"rank {self.rank} alone failed")
        if kind == FAIL_LATE:
            if self.rank != SLOW:
                raise RuntimeError(f"rank {self.rank} failed first")
            time.sleep(1)
            raise RuntimeError(f"rank {self.rank} failed late")
        if self.rank == 0:
            if kind == HANG:
                self.hang_over.wait(20)
            time.sleep(0.05)  # device time: what the ranks already sent is read first
        rows = np.full((len(batch["rows"]), 2), kind, np.float32) if self.rank == 0 else None
        return rows, {"forward_s": 0.0}


class _Thread:
    """multiprocessing.Process over a thread."""

    def __init__(self, target, args, daemon):
        self._t = threading.Thread(target=target, args=args, daemon=daemon)
        self.start, self.join, self.is_alive = self._t.start, self._t.join, self._t.is_alive

    def terminate(self):
        pass

    kill = terminate


class _Queue(queue.Queue):
    """multiprocessing.Queue between threads."""

    _writer = SimpleNamespace(close=lambda: None)

    def cancel_join_thread(self):
        pass


@pytest.fixture
def start(monkeypatch, tmp_path):
    """start(fail_start=(), processes=False): a backend over TP ranks, closed at the end of the
    test. The ranks are threads over `_Rank`, or processes over `_GlooRank`."""
    import torch
    import transformers

    import strands_decider.core as core

    text = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda path: SimpleNamespace(get_text_config=lambda: text),
    )
    (tmp_path / "decision_config.json").write_text(json.dumps(decision_config_fixture()))
    monkeypatch.setattr(core, "load_readout", lambda path: np.ones((255, 2), np.float32))
    threads = SimpleNamespace(Process=_Thread, Queue=_Queue, Pipe=multiprocessing.Pipe)
    spawn = multiprocessing.get_context("spawn")
    monkeypatch.setattr(neuron_model, "Rank", _Rank)
    monkeypatch.setattr(neuron_model, "join_group", lambda rank, world, store: None)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR"):
        monkeypatch.setenv(name, "")  # worker_main sets them: restored after the test
    monkeypatch.setattr(_Rank, "hang_over", threading.Event(), raising=False)
    opened = []

    def make(fail_start=(), processes=False, **opts):
        monkeypatch.setattr(_Rank, "fail_start", tuple(fail_start))
        ctx = spawn if processes else threads
        monkeypatch.setattr(multiprocessing, "get_context", lambda method: ctx)
        opts |= {"applies_readout": False, "threads": torch.get_num_threads()}
        if processes:
            monkeypatch.setattr(neuron_model, "worker_main", _gloo_worker)
            opts |= {"threads": 1, "env": {"GLOO_SOCKET_IFNAME": LOOPBACK}}
        b = neuron.NeuronBackend(str(tmp_path), tp=TP, max_length=512, timeout=60, opts=opts)
        opened.append(b)
        return b

    yield make
    for b in opened:
        b.close()


def _good(backend, tokens) -> None:
    """Each request gets its own rows."""
    for t in tokens:
        rows = backend.forward([t, 9], [[9], [9]])
        assert rows.tolist() == [[t, t]] * 2


def test_requests_after_an_error_on_every_rank_get_their_answers(start) -> None:
    b = start()
    _good(b, [10])
    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"failed:\n(.|\n)*cannot compile"):
            b.forward([FAIL_ALL, 9], [[9]])
        _good(b, range(11, 11 + TP + 1))


def test_requests_after_an_error_on_one_rank_get_their_answers(start) -> None:
    b = start()
    with pytest.raises(RuntimeError, match=rf"rank {SLOW} failed:\n(.|\n)*alone failed"):
        b.forward([FAIL_ONE, 9], [[9]])
    _good(b, range(11, 11 + TP + 1))


def test_ranks_may_fail_the_same_request_at_different_times(start, caplog) -> None:
    """The error is raised once rank SLOW has failed too: the next request finds nothing of it."""
    b = start()
    with pytest.raises(RuntimeError, match="failed first"):
        b.forward([FAIL_LATE, 9], [[9]])
    assert "failed late" in caplog.text
    _good(b, range(11, 11 + TP + 1))


@pytest.mark.parametrize("call", ["warm", "stats", "profile"])
def test_other_requests_after_an_error_on_every_rank(start, tmp_path, call) -> None:
    """The warm-up, stats and profile read the ranks' messages too: none takes an earlier
    request's error for its own, and a failing profile leaves nothing for the next request."""
    b = start()
    with pytest.raises(RuntimeError, match="cannot compile"):
        b.forward([FAIL_ALL, 9], [[9]])
    if call == "warm":
        assert set(b.warm([(4, 8, 2), (8, 8, 1)])) == {"4/8/2", "8/8/1"}
    elif call == "stats":
        assert [s["rank"] for s in b.stats()] == list(range(TP))
    else:
        with pytest.raises(RuntimeError, match=rf"cannot compile state \[{FAIL_ALL}, 8\]"):
            b.profile([FAIL_ALL, 8], [[9]], str(tmp_path / "profile"))
    _good(b, range(11, 11 + TP + 1))


def test_a_hung_rank_times_out_after_an_earlier_error(start) -> None:
    b = start()
    with pytest.raises(RuntimeError, match="cannot compile"):
        b.forward([FAIL_ALL, 9], [[9]])
    b.timeout = 1
    with pytest.raises(TimeoutError, match="no answer"):
        b.forward([HANG, 9], [[9]])
    with pytest.raises(TimeoutError, match="no answer"):  # still hung, and still open
        b.forward([12, 9], [[9]])
    b.timeout = 60
    _Rank.hang_over.set()  # its late rows aren't the next request's
    _good(b, [11, 12])


@pytest.mark.parametrize("ranks", [range(TP), [SLOW]])
def test_an_error_during_start_up_is_raised(start, ranks) -> None:
    with pytest.raises(RuntimeError, match=r"failed to start:\n(.|\n)*no NeuronCore for rank"):
        start(fail_start=ranks)


FAIL, EXIT = 1, 2  # the first token of a pass that goes wrong; the next three are who, when, late
PASSES = 3  # collectives in a pass
ALL = 99


class _GlooRank:
    """Its passes run PASSES all-reduces, whose mean over the ranks is the rows. In a FAIL or EXIT
    pass, rank `who` (or ALL) raises or exits before collective `when` (PASSES: after the last),
    rank r after `late` x r seconds. If none is late, rank 0 sends its rows a second later."""

    on_neuron = False

    def __init__(self, path, world, rank, opts):
        self.world, self.rank, self.compile_s, self.rope_md5 = world, rank, {}, ""
        if opts.get("ignore_sigterm"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)

    def forward(self, batch):
        import torch

        kind, who, when, late = (int(t) for t in batch["ids"][:4])
        x = torch.full((len(batch["rows"]), 2), float(kind))
        for i in range(PASSES + 1):
            if kind in (FAIL, EXIT) and i == when and who in (self.rank, ALL):
                time.sleep(late * self.rank)
                if kind == EXIT:
                    os._exit(3)
                raise RuntimeError(f"rank {self.rank} failed at {i}\nand a second line")
            if i < PASSES:
                torch.distributed.all_reduce(x)
                x /= self.world
        if kind == FAIL and self.rank == 0 and not late:
            time.sleep(1)
        return (x.numpy() if self.rank == 0 else None), {"forward_s": 0.0}


def _gloo_worker(*args) -> None:
    """worker_main over `_GlooRank`, in a rank's own process."""
    join = neuron_model.join_group
    neuron_model.Rank = _GlooRank
    neuron_model.join_group = lambda *a: join(*a, backend="gloo")
    neuron_model.worker_main(*args)


def _assert_shut_down(backend, match: str) -> None:
    """Every rank's process has ended, and every call fails at once with the first failure."""
    assert not [p.pid for p in backend._procs if p.is_alive()]
    calls = {
        "forward": lambda: backend.forward([10, 9], [[9]]),
        "warm": lambda: backend.warm([(4, 8, 2)]),
        "stats": backend.stats,
        "profile": lambda: backend.profile([10, 9], [[9]], "unused"),
    }
    t = time.monotonic()
    for call in calls.values():
        with pytest.raises(RuntimeError, match=rf"(?s){match}.*restart the server"):
            call()
    backend.close()
    backend.close()
    assert time.monotonic() - t < 1


@pytest.mark.parametrize(("who", "when", "opts"), [(SLOW, 1, {}), (0, 0, {"ignore_sigterm": True})])
def test_a_rank_that_fails_alone_shuts_the_backend_down(
    start, monkeypatch, who, when, opts
) -> None:
    """The others are blocked in a collective that it left. Rank 0's next pass would pair with
    them there, and give rows made of both requests."""
    monkeypatch.setattr(neuron, "SYNC_S", 2.0)
    monkeypatch.setattr(neuron, "KILL_S", 2.0)
    b = start(processes=True, **opts)
    _good(b, [10, 11])
    with pytest.raises(RuntimeError, match=rf"rank {who} failed:\n(.|\n)*failed at {when}"):
        b.forward([FAIL, who, when, 0], [[9]])
    _assert_shut_down(b, rf"rank {who} failed.*failed at {when}")


def test_ranks_that_all_fail_stay_in_step(start) -> None:
    """At once or one after another, before a pass's first collective or between two."""
    b = start(processes=True)
    for when, late in ((0, 0), (1, 1), (PASSES, 0)):
        with pytest.raises(RuntimeError, match=f"failed at {when}"):
            b.forward([FAIL, ALL, when, late], [[9]])
        _good(b, [10, 11])
    assert [s["rank"] for s in b.stats()] == list(range(TP))


def test_a_rank_that_fails_after_the_last_collective_stays_in_step(start, caplog) -> None:
    b = start(processes=True)
    with pytest.raises(RuntimeError, match=f"rank 1 failed:\n(.|\n)*failed at {PASSES}"):
        b.forward([FAIL, 1, PASSES, 0], [[9]])  # rank 1 fails before rank 0 sends its rows
    _good(b, [10])
    b.forward([FAIL, SLOW, PASSES, 1], [[9]])  # rank SLOW fails after rank 0 sent them
    _good(b, [11, 12])
    assert f"rank {SLOW} failed" in caplog.text


@pytest.mark.parametrize("idle", [False, True])
def test_a_rank_that_exits_shuts_the_backend_down(start, idle) -> None:
    b = start(processes=True)
    with pytest.raises(RuntimeError, match="failed at 0"):
        b.forward([FAIL, ALL, 0, 0], [[9]])
    _good(b, [10])
    if idle:
        b._procs[1].kill()
        b._procs[1].join()
    # On gloo, unlike on the device, the others see that rank 1 is gone: their error may come first.
    with pytest.raises(RuntimeError, match=r"rank\(s\) \[1\] exited|rank \d failed:"):
        b.forward([10 if idle else EXIT, 1, 1, 0], [[9]])
    _assert_shut_down(b, r"rank\(s\) \[1\] exited")


def test_a_rank_that_fails_alone_after_a_timeout_shuts_the_backend_down(start, monkeypatch) -> None:
    """The next request waits for the ranks to leave the one that timed out before it is sent."""
    monkeypatch.setattr(neuron, "SYNC_S", 2.0)
    b = start(processes=True)
    b.timeout = 1
    with pytest.raises(TimeoutError, match="no answer"):
        b.forward([FAIL, 1, 0, 3], [[9]])
    b.timeout = 30
    with pytest.raises(RuntimeError, match=r"rank 1 failed.*restart the server"):
        b.forward([10, 9], [[9]])
    _assert_shut_down(b, "rank 1 failed")


def test_close_ends_a_call_in_another_thread(start, monkeypatch) -> None:
    monkeypatch.setattr(neuron, "STOP_S", 1.0)
    b = start(processes=True)
    raised = []

    def call():
        try:
            b.forward([FAIL, 1, 0, 60], [[9]])
        except RuntimeError as e:
            raised.append(str(e))

    t = threading.Thread(target=call)
    t.start()
    time.sleep(1)
    b.close()
    assert not [p.pid for p in b._procs if p.is_alive()]
    t.join(20)
    assert raised == ["the Neuron backend is closed"]


@pytest.fixture
def serve(start, monkeypatch, tmp_path):
    """serve(**options): a test client of `serve --device neuron` over a backend from `start`, and
    that backend."""
    from decision_support import model_checkpoint
    from fastapi.testclient import TestClient

    from strands_decider import server

    ckpt = str(model_checkpoint(tmp_path / "ckpt"))

    def make(**options):
        b = start(**options)
        monkeypatch.setattr(neuron, "load_backend", lambda *a, **k: b)
        app = server.create_app(ckpt, device="neuron", warmup=False)
        return TestClient(app, raise_server_exceptions=False), b

    return make


def _health(client) -> dict:
    """What /health answers. /ping answers the same, and neither waits for the backend."""
    t = time.monotonic()
    a, b = client.get("/health"), client.get("/ping")
    assert time.monotonic() - t < 2
    assert (a.status_code, a.content) == (b.status_code, b.content)
    assert a.status_code == (200 if a.json()["status"] == "ok" else 503)
    return a.json()


def test_health_says_closed_after_a_rank_fails_alone(serve, monkeypatch, caplog) -> None:
    """While the failing request waits for the ranks, the backend is still open."""
    from decision_support import request

    monkeypatch.setattr(neuron, "SYNC_S", 5.0)
    client, b = serve(processes=True)
    is_open = _health(client)
    assert is_open["status"] == "ok" and is_open["backend"] == "neuron"
    forward = b.forward
    monkeypatch.setattr(b, "forward", lambda *a, **k: forward([FAIL, 1, 0, 0], [[9]]))
    with ThreadPoolExecutor(1) as pool:
        failing = pool.submit(client.post, "/v1/systemone", json=request())
        deadline = time.monotonic() + 30
        while "rank 1 failed" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.05)
        assert b._lock.locked() and not failing.done()
        assert _health(client) == is_open
        assert failing.result().status_code == 500
    assert _health(client) == {"status": "closed"}  # no error text, no path
    assert "rank 1 failed" in caplog.text and "restart the server" in caplog.text


def test_health_says_closed_after_close(serve) -> None:
    client, b = serve()
    assert _health(client)["status"] == "ok"
    b.close()
    assert _health(client) == {"status": "closed"}


def test_health_does_not_wait_for_a_running_request(serve) -> None:
    client, b = serve()
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(b.forward, [HANG, 9], [[9]])
        while not b._lock.locked():
            time.sleep(0.01)
        assert _health(client)["status"] == "ok"
        assert not running.done()
        _Rank.hang_over.set()
        running.result()
