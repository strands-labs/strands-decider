"""A request that fails on the Neuron ranks fails alone: the next requests get their own answers.
Host-only: the backend and `worker_main` are the real ones, with each rank a thread instead of a
process and a stub in place of `Rank`, whose passes do what the state's first token says."""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from core_support import decision_config_fixture

pytest.importorskip("torch")
pytest.importorskip("transformers")

from strands_decider.backends import neuron, neuron_model

TP = 4
FAIL_ALL, FAIL_ONE, FAIL_LATE, DIE, HANG = 1, 2, 3, 4, 5  # any other token: a good pass
AFTER_LATE = 101  # a good pass whose rows wait for rank SLOW to leave the FAIL_LATE one
EVENTS = ("rank 0 is in the next pass", "rank SLOW is in the next pass", "the hang is over")
SLOW = TP - 1  # the rank that fails alone, fails late, or exits


class _Rank:
    fail_start: tuple[int, ...] = ()
    events: dict[str, threading.Event]

    def __init__(self, path, world, rank, opts):
        if rank in self.fail_start:
            raise RuntimeError(f"no NeuronCore for rank {rank}")
        self.rank, self.compile_s, self.rope_md5 = rank, {}, ""

    def forward(self, batch):
        kind = int(batch["ids"][0])
        if kind == FAIL_ALL:
            raise RuntimeError(f"cannot compile state {batch['ids'][:2].tolist()}")
        if self.rank == SLOW:
            if kind == FAIL_ONE:
                raise RuntimeError(f"rank {self.rank} alone failed")
            if kind == DIE:
                raise SystemExit
        if kind == FAIL_LATE:
            if self.rank != SLOW:
                raise RuntimeError(f"rank {self.rank} failed first")
            self.events["rank 0 is in the next pass"].wait(10)
            raise RuntimeError(f"rank {self.rank} failed late")
        if kind == AFTER_LATE and self.rank == SLOW:
            self.events["rank SLOW is in the next pass"].set()
        if self.rank == 0:
            if kind == AFTER_LATE:
                self.events["rank 0 is in the next pass"].set()
                self.events["rank SLOW is in the next pass"].wait(10)
            if kind == HANG:
                self.events["the hang is over"].wait(20)
            time.sleep(0.05)  # device time: what the ranks already sent is read first
        rows = np.full((len(batch["rows"]), 2), kind, np.float32) if self.rank == 0 else None
        return rows, {"forward_s": 0.0}


class _Thread:
    """multiprocessing.Process over a thread."""

    def __init__(self, target, args, daemon):
        def run():
            with contextlib.suppress(SystemExit):
                target(*args)

        self._t = threading.Thread(target=run, daemon=daemon)
        self.start, self.join, self.is_alive = self._t.start, self._t.join, self._t.is_alive

    def terminate(self):
        pass


@pytest.fixture
def start(monkeypatch, tmp_path):
    """start(fail_start=()): a backend over TP ranks, closed at the end of the test."""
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
    ctx = SimpleNamespace(Process=_Thread, Queue=queue.Queue, Pipe=multiprocessing.Pipe)
    monkeypatch.setattr(multiprocessing, "get_context", lambda method: ctx)
    monkeypatch.setattr(neuron_model, "Rank", _Rank)
    monkeypatch.setattr(neuron_model, "join_group", lambda rank, world, store: None)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR"):
        monkeypatch.setenv(name, "")  # worker_main sets them: restored after the test
    monkeypatch.setattr(_Rank, "events", {k: threading.Event() for k in EVENTS}, raising=False)
    opened = []

    def make(fail_start=()):
        monkeypatch.setattr(_Rank, "fail_start", tuple(fail_start))
        opts = {"applies_readout": False, "threads": torch.get_num_threads()}
        b = neuron.NeuronBackend(str(tmp_path), tp=TP, max_length=512, timeout=30, opts=opts)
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


def test_a_slow_ranks_late_error_does_not_fail_the_next_request(start, caplog) -> None:
    """Rank SLOW reports its error only once the next request runs; that request gets its rows,
    and the error is logged."""
    b = start()
    with pytest.raises(RuntimeError, match="failed first"):
        b.forward([FAIL_LATE, 9], [[9]])
    _good(b, [AFTER_LATE, 12, 13, 14, 15])
    assert "failed late" in caplog.text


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


def test_a_rank_that_exits_is_reported_after_an_earlier_error(start) -> None:
    b = start()
    with pytest.raises(RuntimeError, match="cannot compile"):
        b.forward([FAIL_ALL, 9], [[9]])
    with pytest.raises(RuntimeError, match=rf"rank\(s\) \[{SLOW}\] exited"):
        b.forward([DIE, 9], [[9]])  # rank 0 may still answer this one
        b.stats()


def test_a_hung_rank_times_out_after_an_earlier_error(start) -> None:
    b = start()
    with pytest.raises(RuntimeError, match="cannot compile"):
        b.forward([FAIL_ALL, 9], [[9]])
    b.timeout = 1
    with pytest.raises(TimeoutError, match="no answer"):
        b.forward([HANG, 9], [[9]])
    b.timeout = 30
    _Rank.events["the hang is over"].set()  # its late rows aren't the next request's
    _good(b, [11, 12])


@pytest.mark.parametrize("ranks", [range(TP), [SLOW]])
def test_an_error_during_start_up_is_raised(start, ranks) -> None:
    with pytest.raises(RuntimeError, match=r"failed to start:\n(.|\n)*no NeuronCore for rank"):
        start(fail_start=ranks)
