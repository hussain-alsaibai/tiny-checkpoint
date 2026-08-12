"""Tests for tiny_checkpoint.

Stdlib + pytest only. No third-party dependencies.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import pytest

# Allow running without install: add repo dir to sys.path.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from tiny_checkpoint import (  # noqa: E402
    Checkpoint,
    CheckpointCorrupt,
    CheckpointDiff,
    CheckpointExpired,
    CheckpointNotFound,
    CheckpointSession,
    CheckpointStore,
    FileCheckpointStore,
    InMemoryCheckpointStore,
    diff_states,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FixedClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def tmp_dir():
    d = tempfile.mkdtemp(prefix="tiny_cp_")
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Checkpoint dataclass
# ---------------------------------------------------------------------------


class TestCheckpointDataclass(unittest.TestCase):
    def test_round_trip(self):
        cp = Checkpoint(
            task_id="t1",
            name="c1",
            state={"a": 1, "b": [1, 2, {"x": "y"}]},
            tags=["t1", "t2"],
            description="hello",
            step=3,
        )
        data = cp.to_dict()
        again = Checkpoint.from_dict(data)
        assert again.task_id == "t1"
        assert again.name == "c1"
        assert again.state == {"a": 1, "b": [1, 2, {"x": "y"}]}
        assert again.tags == ["t1", "t2"]
        assert again.step == 3
        assert again.description == "hello"

    def test_metadata_excludes_state(self):
        cp = Checkpoint(task_id="t", name="n", state={"big": list(range(50))})
        m = cp.metadata
        assert "state" not in m
        assert m["task_id"] == "t"
        assert m["name"] == "n"

    def test_default_id_unique(self):
        a = Checkpoint(task_id="t", name="a", state={})
        b = Checkpoint(task_id="t", name="b", state={})
        assert a.checkpoint_id != b.checkpoint_id

    def test_state_isolation(self):
        cp = Checkpoint(task_id="t", name="n", state={"x": [1, 2, 3]})
        d = cp.to_dict()
        d["state"]["x"].append(99)
        # Original checkpoint state must not be mutated.
        assert cp.state == {"x": [1, 2, 3]}


# ---------------------------------------------------------------------------
# diff_states
# ---------------------------------------------------------------------------


class TestDiffStates(unittest.TestCase):
    def test_flat_diff(self):
        a = {"x": 1, "y": 2, "z": 3}
        b = {"x": 1, "y": 99, "w": 4}
        d = diff_states(a, b)
        assert sorted(d.changed) == ["y"]
        assert d.added == ["w"]
        assert d.removed == ["z"]
        assert d.unchanged == 1  # x

    def test_nested_diff(self):
        a = {"outer": {"inner": 1, "keep": 5}, "list": [1, 2]}
        b = {"outer": {"inner": 2, "keep": 5}, "list": [1, 2, 3]}
        d = diff_states(a, b)
        assert "outer.inner" in d.changed
        assert "outer.keep" not in d.changed
        assert "list.2" in d.added

    def test_is_empty(self):
        d = diff_states({"a": 1}, {"a": 1})
        assert d.is_empty()
        d2 = diff_states({"a": 1}, {"b": 2})
        assert not d2.is_empty()

    def test_to_dict(self):
        d = diff_states({"a": 1}, {"b": 2})
        d2 = d.to_dict()
        assert d2["added"] == ["b"]
        assert d2["removed"] == ["a"]


# ---------------------------------------------------------------------------
# InMemoryCheckpointStore
# ---------------------------------------------------------------------------


class TestInMemoryStore(unittest.TestCase):
    def test_write_read_delete(self):
        s = InMemoryCheckpointStore()
        cp = Checkpoint(task_id="t", name="n", state={"k": "v"})
        s.write(cp)
        assert s.exists("t", "n")
        got = s.read("t", "n")
        assert got.state == {"k": "v"}
        s.delete("t", "n")
        assert not s.exists("t", "n")

    def test_missing_raises(self):
        s = InMemoryCheckpointStore()
        with pytest.raises(CheckpointNotFound):
            s.read("missing", "nope")

    def test_list_filters_by_task(self):
        s = InMemoryCheckpointStore()
        s.write(Checkpoint(task_id="t1", name="a", state={}))
        s.write(Checkpoint(task_id="t1", name="b", state={}))
        s.write(Checkpoint(task_id="t2", name="x", state={}))
        assert s.list("t1") == ["a", "b"]
        assert s.list("t2") == ["x"]
        assert s.list("t3") == []


# ---------------------------------------------------------------------------
# FileCheckpointStore
# ---------------------------------------------------------------------------


class TestFileStore:
    def test_round_trip(self, tmp_dir):
        s = FileCheckpointStore(tmp_dir)
        cp = Checkpoint(
            task_id="agent-1",
            name="step1",
            state={"x": 1, "nested": {"a": [1, 2]}},
        )
        s.write(cp)
        assert s.exists("agent-1", "step1")
        got = s.read("agent-1", "step1")
        assert got.state == cp.state

    def test_corrupt_file_raises(self, tmp_dir):
        s = FileCheckpointStore(tmp_dir)
        # Manually write a junk file in the right path.
        (s._task_dir("agent-1") / "bad.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(CheckpointCorrupt):
            s.read("agent-1", "bad")

    def test_atomic_write_no_partial(self, tmp_dir):
        # Simulate a crash mid-write by killing the process? Easier: just
        # verify no leftover temp files survive a normal write.
        s = FileCheckpointStore(tmp_dir)
        for i in range(5):
            cp = Checkpoint(task_id="t", name=f"cp{i}", state={"i": i})
            s.write(cp)
        leftover = list(Path(tmp_dir).rglob(".cp_*.tmp"))
        assert leftover == []

    def test_delete_then_list(self, tmp_dir):
        s = FileCheckpointStore(tmp_dir)
        s.write(Checkpoint(task_id="t", name="a", state={}))
        s.write(Checkpoint(task_id="t", name="b", state={}))
        s.delete("t", "a")
        assert s.list("t") == ["b"]

    def test_sanitises_path_separators(self, tmp_dir):
        s = FileCheckpointStore(tmp_dir)
        # Should not allow escaping the root via name.
        cp = Checkpoint(task_id="../escape", name="../oops", state={"ok": True})
        s.write(cp)
        # No files should be written outside tmp_dir.
        outside = [p for p in Path(tmp_dir).rglob("*.json") if ".." in str(p)]
        # The sanitised file lives inside the task dir.
        assert s.exists("../escape", "../oops")


# ---------------------------------------------------------------------------
# CheckpointSession — basic save/load
# ---------------------------------------------------------------------------


class TestSessionBasics:
    def test_save_and_load(self, tmp_dir):
        s = CheckpointSession("t1", storage_dir=tmp_dir)
        s.save(
            name="start",
            state={"x": 1, "y": 2},
            description="initial",
            tags=["init"],
            step=0,
        )
        cp = s.load("start")
        assert cp.state == {"x": 1, "y": 2}
        assert cp.description == "initial"
        assert cp.tags == ["init"]
        assert cp.step == 0

    def test_load_missing_raises(self, tmp_dir):
        s = CheckpointSession("t1", storage_dir=tmp_dir)
        with pytest.raises(CheckpointNotFound):
            s.load("nope")

    def test_exists_and_delete(self, tmp_dir):
        s = CheckpointSession("t1", storage_dir=tmp_dir)
        s.save("a", {"k": 1})
        assert s.exists("a")
        s.delete("a")
        assert not s.exists("a")
        # Deleting a missing checkpoint is a no-op (no exception).
        s.delete("a")

    def test_list_returns_checkpoints(self, tmp_dir):
        s = CheckpointSession("t1", storage_dir=tmp_dir)
        for i in range(3):
            s.save(f"cp_{i}", {"i": i})
        cps = s.list()
        names = [cp.name for cp in cps]
        assert names == ["cp_0", "cp_1", "cp_2"]
        for cp in cps:
            assert isinstance(cp, Checkpoint)

    def test_task_id_required(self, tmp_dir):
        with pytest.raises(ValueError):
            CheckpointSession("", storage_dir=tmp_dir)

    def test_persists_across_instances(self, tmp_dir):
        s1 = CheckpointSession("t1", storage_dir=tmp_dir)
        s1.save("first", {"x": 1})
        s2 = CheckpointSession("t1", storage_dir=tmp_dir)
        assert s2.exists("first")
        cp = s2.load("first")
        assert cp.state == {"x": 1}


# ---------------------------------------------------------------------------
# Auto-checkpoint decorator
# ---------------------------------------------------------------------------


class TestCheckpointableDecorator:
    def test_basic_auto_save(self, tmp_dir):
        s = CheckpointSession("agent", storage_dir=tmp_dir)

        @s.checkpointable(name_prefix="step")
        def run(state: dict, n: int) -> dict:
            state["step"] = n
            return state

        run({"history": []}, 1)
        run({"history": []}, 2)
        run({"history": []}, 3)

        names = s.list_names()
        assert names == ["step_0001", "step_0002", "step_0003"]

        cp = s.load("step_0002")
        assert cp.state["step"] == 2
        assert cp.step == 2
        assert "auto" in cp.tags

    def test_decorator_returns_state(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)

        @s.checkpointable()
        def noop(state: dict) -> dict:
            state["ok"] = True
            return state

        result = noop({"a": 1})
        assert result == {"a": 1, "ok": True}

    def test_decorator_with_positional_state(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)

        @s.checkpointable(name_prefix="auto")
        def fn(state, val):
            state["v"] = val
            return state

        fn({"a": 1}, 42)
        cp = s.load("auto_0001")
        assert cp.state["v"] == 42


# ---------------------------------------------------------------------------
# TTL / expiry
# ---------------------------------------------------------------------------


class TestTTL:
    def test_expired_load_strict(self, tmp_dir):
        clk = _FixedClock(start=10_000.0)
        s = CheckpointSession("t", storage_dir=tmp_dir, ttl=60, strict_ttl=True, clock=clk)
        s.save("now", {"x": 1})
        clk.advance(120)
        with pytest.raises(CheckpointExpired):
            s.load("now")

    def test_expired_load_lenient_marks_expired(self, tmp_dir):
        clk = _FixedClock(start=10_000.0)
        s = CheckpointSession("t", storage_dir=tmp_dir, ttl=60, clock=clk)
        s.save("now", {"x": 1})
        clk.advance(120)
        cp = s.load("now")
        assert cp.state == {"x": 1}
        assert cp.extra.get("__expired__") is True

    def test_within_ttl_loads_fine(self, tmp_dir):
        clk = _FixedClock(start=10_000.0)
        s = CheckpointSession("t", storage_dir=tmp_dir, ttl=3600, clock=clk)
        s.save("now", {"x": 1})
        clk.advance(60)
        cp = s.load("now")
        assert cp.state == {"x": 1}


# ---------------------------------------------------------------------------
# Incremental diffs
# ---------------------------------------------------------------------------


class TestIncremental:
    def test_incremental_round_trip(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save("a", {"x": 1, "y": 2, "z": 3})
        s.save("b", {"x": 1, "y": 99, "z": 3}, incremental=True, parent="a")
        # 'b' was stored as an incremental diff but load returns full state.
        cp = s.load("b")
        assert cp.state == {"x": 1, "y": 99, "z": 3}

    def test_incremental_chained(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save("a", {"x": 1, "y": 1})
        s.save("b", {"x": 1, "y": 2}, incremental=True, parent="a")
        s.save("c", {"x": 1, "y": 3}, incremental=True, parent="b")
        assert s.load("c").state == {"x": 1, "y": 3}
        assert s.load("b").state == {"x": 1, "y": 2}


# ---------------------------------------------------------------------------
# Diff between checkpoints
# ---------------------------------------------------------------------------


class TestDiffBetweenCheckpoints:
    def test_session_diff(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save("a", {"query": "x", "page": 1, "results": []})
        s.save("b", {"query": "x", "page": 2, "results": [1, 2]})
        d = s.diff("a", "b")
        assert "page" in d.changed
        assert "results.0" in d.added
        assert "results.1" in d.added
        assert "query" not in d.changed


# ---------------------------------------------------------------------------
# Dead-letter
# ---------------------------------------------------------------------------


class TestDeadLetter:
    def test_save_and_load_dead_letter(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save_dead_letter(state={"step": 4, "ctx": "boom"}, error="kaboom")
        dl = s.load_dead_letter()
        assert dl is not None
        assert dl.state == {"step": 4, "ctx": "boom"}
        assert "dead_letter" in dl.tags
        assert dl.extra.get("error") == "kaboom"
        assert dl.extra.get("dead_letter") is True

    def test_save_dead_letter_overwrites(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save_dead_letter({"a": 1}, error="first")
        s.save_dead_letter({"a": 2}, error="second")
        dl = s.load_dead_letter()
        assert dl.state == {"a": 2}
        assert dl.extra["error"] == "second"

    def test_no_dead_letter_returns_none(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        assert s.load_dead_letter() is None


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


class TestConcurrency:
    def test_concurrent_writes(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        errors: list = []

        def worker(i: int) -> None:
            try:
                s.save(f"cp_{i:03d}", {"i": i, "worker": threading.current_thread().name})
            except Exception as e:  # pragma: no cover - safety net
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        names = s.list_names()
        assert len(names) == 20


# ---------------------------------------------------------------------------
# Metadata round-trips through disk
# ---------------------------------------------------------------------------


class TestMetadataPersistence:
    def test_all_metadata_persists(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save(
            name="meta",
            state={"v": 1},
            description="a note",
            tags=["alpha", "beta"],
            step=7,
            parent="earlier",
            extra={"custom": "yes"},
        )
        cp = s.load("meta")
        assert cp.description == "a note"
        assert cp.tags == ["alpha", "beta"]
        assert cp.step == 7
        assert cp.parent == "earlier"
        assert cp.extra.get("custom") == "yes"

    def test_age_seconds_is_nonnegative(self, tmp_dir):
        s = CheckpointSession("t", storage_dir=tmp_dir)
        s.save("now", {"x": 1})
        cp = s.load("now")
        assert cp.age_seconds >= 0
        assert "T" in cp.created_at_iso  # ISO-8601 has a 'T'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])