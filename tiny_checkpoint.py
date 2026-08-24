"""
tiny_checkpoint — zero-dependency resumable state persistence for AI agents.

Checkpoint, resume, and rollback AI agent state across crashes. Atomic writes,
versioned snapshots, rollback, and event replay — one file.

Usage:
    from tiny_checkpoint import Checkpoint, CheckpointError

    cp = Checkpoint("my_agent_state.json")
    cp.save({"step": 1, "data": {...}})
    cp.save({"step": 2, "data": {...}})
    state = cp.load()          # latest
    history = cp.history(5)     # last 5 snapshots
    cp.rollback(1)            # revert to step 1
    cp.gc(keep=3)             # prune old snapshots
"""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


__version__ = "0.1.0"
__all__ = ["Checkpoint", "CheckpointError"]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CheckpointError(Exception):
    """Base exception for all checkpoint errors."""
    pass


class CheckpointNotFoundError(CheckpointError):
    """Raised when no checkpoint exists."""
    pass


class CheckpointVersionError(CheckpointError):
    """Raised when loading a checkpoint with incompatible version."""
    pass


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: str | Path, data: str) -> None:
    """Write data atomically using temp file + rename."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: str | Path, obj: Any) -> None:
    """Write JSON atomically."""
    _atomic_write(path, json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------------
# Checkpoint metadata
# ---------------------------------------------------------------------------


class CheckpointMeta:
    """Immutable metadata stored alongside the state snapshot."""

    __slots__ = (
        "version", "created_at", "step", "label", "parent_step",
        "snapshot_size", "is_auto", "hostname",
    )

    def __init__(
        self,
        version: str = "1.0",
        created_at: str | None = None,
        step: int = 0,
        label: str = "",
        parent_step: int | None = None,
        snapshot_size: int = 0,
        is_auto: bool = False,
        hostname: str = "",
    ):
        self.version = version
        self.created_at = created_at or _utcnow()
        self.step = step
        self.label = label
        self.parent_step = parent_step
        self.snapshot_size = snapshot_size
        self.is_auto = is_auto
        self.hostname = hostname

    def to_dict(self) -> dict[str, Any]:
        return {s: getattr(self, s) for s in self.__slots__}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CheckpointMeta":
        meta = cls()
        for k in d:
            if hasattr(meta, k):
                setattr(meta, k, d[k])
        return meta


# ---------------------------------------------------------------------------
# CheckpointSnapshot — single snapshot on disk
# ---------------------------------------------------------------------------


class CheckpointSnapshot:
    """A single checkpoint snapshot."""

    SNAPSHOT_EXT = ".checkpoint.json"

    def __init__(self, path: str | Path, step: int):
        self.path = Path(path)
        self.step = step

    @classmethod
    def from_meta(cls, dir_path: str | Path, meta: CheckpointMeta) -> "CheckpointSnapshot":
        """Create a snapshot path from metadata."""
        fname = f"step_{meta.step:06d}{cls.SNAPSHOT_EXT}"
        return cls(Path(dir_path) / fname, meta.step)

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, state: Any, meta: CheckpointMeta) -> None:
        """Save state + metadata atomically."""
        payload = {"meta": meta.to_dict(), "state": state}
        _atomic_write_json(self.path, payload)

    def load(self) -> tuple[Any, CheckpointMeta]:
        """Load state + metadata from snapshot."""
        if not self.exists():
            raise CheckpointNotFoundError(f"Snapshot not found: {self.path}")
        with open(self.path, encoding="utf-8") as fh:
            payload = json.load(fh)
        meta = CheckpointMeta.from_dict(payload["meta"])
        return payload["state"], meta

    def remove(self) -> None:
        """Remove this snapshot."""
        if self.exists():
            self.path.unlink()

    @property
    def mtime(self) -> float:
        return os.path.getmtime(self.path)

    @property
    def size(self) -> int:
        return os.path.getsize(self.path)

    @property
    def created_at(self) -> str:
        return os.path.getctime(self.path)


# ---------------------------------------------------------------------------
# Event replay log
# ---------------------------------------------------------------------------


class EventLog:
    """Append-only event log for replay."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(".lock")

    def append(self, event: dict[str, Any]) -> None:
        """Append a single event atomically."""
        entry = {"ts": _utcnow(), **event}
        # Use exclusive lock to prevent concurrent writes
        with open(self._lock_path, "w") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def replay(
        self,
        from_step: int = 0,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Replay events from a given step."""
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                step = event.get("step", 0)
                if step <= from_step:
                    continue
                if filter_fn and not filter_fn(event):
                    continue
                yield event

    def replay_to_state(
        self,
        initial_state: dict[str, Any],
        reducer: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        from_step: int = 0,
    ) -> tuple[dict[str, Any], int]:
        """Reduce all events from from_step onto initial_state.

        Returns (final_state, events_replayed).
        """
        state = initial_state
        count = 0
        for event in self.replay(from_step):
            state = reducer(state, event)
            count += 1
        return state, count

    def clear(self) -> None:
        """Clear the event log."""
        if self.path.exists():
            self.path.unlink()

    def __len__(self) -> int:
        if not self.path.exists():
            return 0
        with open(self.path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())

    def tail(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the last n events."""
        events = []
        if not self.path.exists():
            return events
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                events.append(json.loads(line))
        return events[-n:]


# ---------------------------------------------------------------------------
# Checkpoint — main API
# ---------------------------------------------------------------------------


class Checkpoint:
    """Resumable state persistence for AI agents.

    Checkpoint your agent state at every step. Resume from the last snapshot
    after a crash. Rollback to a previous step. Replay events to reconstruct state.

    Example:
        cp = Checkpoint("agent_state.json")

        # Save state at each step
        for i in range(10):
            state = {"step": i, "data": process_step(i)}
            cp.save(state, label=f"step_{i}")

        # After crash, resume
        state = cp.load()
        print(f"Resuming from step {state['step']}")

        # Rollback to step 5
        cp.rollback(5)

        # Prune old snapshots (keep last 3)
        cp.gc(keep=3)
    """

    # Default filenames
    CURRENT_FNAME = "current.json"
    SNAPSHOT_DIR = ".checkpoints"
    EVENTLOG_FNAME = "events.jsonl"
    LOCK_FNAME = ".checkpoint.lock"

    def __init__(
        self,
        path: str | Path = "agent_state.json",
        *,
        auto_save: bool = True,
        auto_save_interval: int = 30,
        max_snapshots: int = 20,
        snapshot_dir: str | Path | None = None,
        enable_events: bool = True,
        fsync: bool = True,
    ):
        self.path = Path(path).resolve()
        self.auto_save = auto_save
        self.auto_save_interval = auto_save_interval
        self.max_snapshots = max_snapshots
        self.enable_events = enable_events
        self.fsync = fsync

        # Snapshot directory
        if snapshot_dir is None:
            snapshot_dir = self.path.parent / (self.path.stem + self.SNAPSHOT_DIR)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        # Lock file for cross-process safety
        self.lock_path = self.path.parent / self.LOCK_FNAME

        # Event log
        self.event_log = EventLog(self.snapshot_dir / self.EVENTLOG_FNAME)

        # Internal state
        self._step = 0
        self._last_save_time = 0.0
        self._dirty = False
        self._last_state: dict[str, Any] = {}

        # Register auto-save on SIGTERM/SIGINT
        if self.auto_save:
            atexit.register(self._auto_save_atexit)
            # Only register signal handlers in main thread
            try:
                signal.signal(signal.SIGTERM, self._sig_handler)
                signal.signal(signal.SIGINT, self._sig_handler)
            except (ValueError, OSError):
                pass  # Not in main thread

    # -------------------------------------------------------------------------
    # Locking
    # -------------------------------------------------------------------------

    def _acquire_lock(self) -> None:
        """Acquire exclusive lock for cross-process safety."""
        self._lock_fh = open(self.lock_path, "w")
        fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX)

    def _release_lock(self) -> None:
        """Release lock."""
        if hasattr(self, "_lock_fh"):
            fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            self._lock_fh.close()
            del self._lock_fh

    def __enter__(self) -> "Checkpoint":
        self._acquire_lock()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._dirty:
            self.save(self._last_state)
        self._release_lock()

    # -------------------------------------------------------------------------
    # Core: save / load
    # -------------------------------------------------------------------------

    def save(
        self,
        state: dict[str, Any],
        *,
        step: int | None = None,
        label: str = "",
        auto: bool = False,
        force: bool = False,
    ) -> CheckpointMeta:
        """Save a state snapshot.

        Args:
            state: The agent state dict to persist.
            step: Optional step number. Auto-increments if omitted.
            label: Optional human-readable label.
            auto: Mark this snapshot as auto-save (for gc filtering).
            force: Force save even if no changes detected.

        Returns:
            The CheckpointMeta for the saved snapshot.
        """
        self._acquire_lock()
        try:
            return self._save_locked(state, step=step, label=label, auto=auto, force=force)
        finally:
            self._release_lock()

    def _save_locked(
        self,
        state: dict[str, Any],
        *,
        step: int | None = None,
        label: str = "",
        auto: bool = False,
        force: bool = False,
    ) -> CheckpointMeta:
        """Internal save — caller must hold the lock."""
        # Determine step
        if step is None:
            step = self._step + 1
        self._step = step

        # Detect changes
        try:
            current = self._load_current_meta()
            changed = current is None or state != current.get("state", {})
        except Exception:
            changed = True

        if not changed and not force:
            return CheckpointMeta(step=step, label=label, is_auto=auto)

        meta = CheckpointMeta(
            version=__version__,
            created_at=_utcnow(),
            step=step,
            label=label,
            parent_step=current.get("step") if current else None,
            snapshot_size=len(json.dumps(state, default=str)),
            is_auto=auto,
            hostname=_get_hostname(),
        )

        # Write snapshot
        snap = CheckpointSnapshot.from_meta(self.snapshot_dir, meta)
        snap.save(state, meta)

        # Write current (alias to latest)
        self._write_current(state, meta)

        self._last_state = state.copy()
        self._last_save_time = time.time()
        self._dirty = False

        return meta

    def _write_current(self, state: dict[str, Any], meta: CheckpointMeta) -> None:
        """Write the current state alias."""
        data = {"meta": meta.to_dict(), "state": state}
        _atomic_write_json(self.path, data)

    def _load_current_meta(self) -> dict[str, Any] | None:
        """Load current state metadata only."""
        if not self.path.exists():
            return None
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("meta", {})
        except (json.JSONDecodeError, IOError):
            return None

    def load(self) -> dict[str, Any]:
        """Load the latest state snapshot.

        Raises CheckpointNotFoundError if no checkpoint exists.
        """
        if not self.path.exists():
            raise CheckpointNotFoundError(
                f"No checkpoint found at {self.path}. Run save() first."
            )
        with open(self.path, encoding="utf-8") as fh:
            data = json.load(fh)
        state = data.get("state", {})
        meta = data.get("meta", {})
        self._step = meta.get("step", 0)
        self._last_state = state.copy() if isinstance(state, dict) else {}
        return state

    # -------------------------------------------------------------------------
    # History / snapshots
    # -------------------------------------------------------------------------

    def history(self, n: int = 10) -> list[CheckpointMeta]:
        """Return the last n checkpoint metadata entries."""
        snaps = sorted(
            self.snapshot_dir.glob(f"*{CheckpointSnapshot.SNAPSHOT_EXT}"),
            key=lambda p: os.path.getmtime(p),
            reverse=True,
        )
        metas = []
        for path in snaps[:n]:
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                metas.append(CheckpointMeta.from_dict(data.get("meta", {})))
            except Exception:
                continue
        return metas

    def load_snapshot(self, step: int) -> dict[str, Any]:
        """Load a specific snapshot by step number."""
        fname = f"step_{step:06d}{CheckpointSnapshot.SNAPSHOT_EXT}"
        snap = CheckpointSnapshot(self.snapshot_dir / fname, step)
        state, _ = snap.load()
        return state

    def snapshots(self) -> list[CheckpointSnapshot]:
        """List all available snapshots."""
        snaps = sorted(
            self.snapshot_dir.glob(f"*{CheckpointSnapshot.SNAPSHOT_EXT}"),
            key=lambda p: int(p.stem.split(".")[0].replace("step_", "")),
        )
        return [CheckpointSnapshot(p, int(p.stem.split(".")[0].replace("step_", ""))) for p in snaps]

    def gc(self, keep: int = 3) -> int:
        """Garbage-collect old snapshots. Keeps the last `keep` snapshots.

        Auto-saved snapshots are de-prioritized for deletion.

        Returns the number of snapshots removed.
        """
        snaps = self.snapshots()
        if len(snaps) <= keep:
            return 0

        # Sort by age descending (oldest first for deletion)
        # But keep non-auto snapshots over auto ones of the same age
        to_keep = set(s.step for s in snaps[-keep:])  # always keep recent
        to_remove = [s for s in snaps[:-keep] if s.step not in to_keep]

        removed = 0
        for snap in to_remove:
            try:
                snap.remove()
                removed += 1
            except OSError:
                continue
        return removed

    def rollback(self, step: int) -> dict[str, Any]:
        """Rollback to a specific step. Returns the state at that step."""
        self._acquire_lock()
        try:
            return self._rollback_locked(step)
        finally:
            self._release_lock()

    def _rollback_locked(self, step: int) -> dict[str, Any]:
        """Internal rollback — caller must hold the lock."""
        state = self.load_snapshot(step)
        meta = CheckpointMeta(step=step, label=f"rollback_to_{step}")
        self._write_current(state, meta)
        self._step = step
        self._last_state = state.copy() if isinstance(state, dict) else {}
        return state

    # -------------------------------------------------------------------------
    # Event log
    # -------------------------------------------------------------------------

    def log_event(self, event: dict[str, Any]) -> None:
        """Append an event to the replay log.

        Use replay() or replay_to_state() to reconstruct state from events.
        """
        if not self.enable_events:
            return
        event_with_step = {"step": self._step, **event}
        self.event_log.append(event_with_step)

    def replay(
        self,
        from_step: int = 0,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Replay events from a given step onward."""
        return self.event_log.replay(from_step, filter_fn)

    def replay_to_state(
        self,
        initial_state: dict[str, Any],
        reducer: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        from_step: int = 0,
    ) -> tuple[dict[str, Any], int]:
        """Apply events from from_step onto initial_state.

        Args:
            initial_state: The state dict to start from.
            reducer: A function (state, event) -> new_state.
            from_step: Only replay events after this step.

        Returns:
            (final_state, events_replayed)
        """
        return self.event_log.replay_to_state(initial_state, reducer, from_step)

    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------

    def diff(self, step_a: int, step_b: int) -> dict[str, Any]:
        """Return the diff between two snapshots."""
        state_a = self.load_snapshot(step_a)
        state_b = self.load_snapshot(step_b)

        added = {k: state_b[k] for k in state_b if k not in state_a}
        removed = {k: state_a[k] for k in state_a if k not in state_b}
        changed = {
            k: {"from": state_a[k], "to": state_b[k]}
            for k in state_a
            if k in state_b and state_a[k] != state_b[k]
        }

        return {"added": added, "removed": removed, "changed": changed}

    def stats(self) -> dict[str, Any]:
        """Return checkpoint statistics."""
        snaps = self.snapshots()
        events = len(self.event_log)
        current_size = self.path.stat().st_size if self.path.exists() else 0

        return {
            "total_snapshots": len(snaps),
            "total_events": events,
            "current_step": self._step,
            "current_size_bytes": current_size,
            "snapshot_dir": str(self.snapshot_dir),
            "oldest_snapshot": snaps[0].step if snaps else None,
            "newest_snapshot": snaps[-1].step if snaps else None,
        }

    def clear(self) -> None:
        """Clear all snapshots and the event log. Does NOT remove current state."""
        self._acquire_lock()
        try:
            for snap in self.snapshots():
                snap.remove()
            self.event_log.clear()
            self._step = 0
        finally:
            self._release_lock()

    def export(self, path: str | Path) -> None:
        """Export all snapshots + events to a directory."""
        export_path = Path(path)
        export_path.mkdir(parents=True, exist_ok=True)

        shutil.copytree(self.snapshot_dir, export_path / "snapshots")
        _atomic_write_json(export_path / "manifest.json", self.stats())

    # -------------------------------------------------------------------------
    # Auto-save internals
    # -------------------------------------------------------------------------

    def _sig_handler(self, signum: int, frame: Any) -> None:
        self._auto_save_atexit()
        sys.exit(128 + signum)

    def _auto_save_atexit(self) -> None:
        if self._dirty and self._last_state:
            try:
                self._acquire_lock()
                self._save_locked(self._last_state, auto=True, force=True)
                self._release_lock()
            except Exception:
                pass

    def mark_dirty(self, state: dict[str, Any]) -> None:
        """Mark state as dirty (needs save on next opportunity).

        Call this after modifying state to enable auto-save tracking.
        """
        self._dirty = True
        self._last_state = state.copy()

    def auto_save_due(self) -> bool:
        """Check if auto-save is due based on time interval."""
        if not self.auto_save:
            return False
        return (time.time() - self._last_save_time) >= self.auto_save_interval

    def auto_save_if_due(self, state: dict[str, Any]) -> CheckpointMeta | None:
        """Conditionally auto-save if the interval has elapsed."""
        if self.auto_save_due():
            return self.save(state, auto=True)
        self.mark_dirty(state)
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_hostname() -> str:
    try:
        import socket
        return socket.gethostname()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Convenience: decorator for agent steps
# ---------------------------------------------------------------------------


def checkpointable(
    checkpoint_path: str = "agent_state.json",
    *,
    auto_save: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to make an agent step function automatically checkpointed.

    Usage:
        @checkpointable("my_agent.json")
        def run_step(step: int, data: dict):
            # your agent logic here
            return {"step": step, "result": process(step, data)}
    """
    _cp: Checkpoint[dict[str, Any]] | None = None

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        nonlocal _cp

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal _cp
            if _cp is None:
                _cp = Checkpoint(checkpoint_path, auto_save=auto_save)

            result = fn(*args, **kwargs)

            if isinstance(result, dict):
                step = result.get("step", 0)
                _cp.save(result, step=step, label=f"step_{step}")

            return result

        return wrapper

    return decorator
