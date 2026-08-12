"""
tiny-checkpoint: Zero-dependency checkpoint/suspend/resume for long-running AI agents.

Save agent state (variables, call stack, tool results) to disk at arbitrary points.
Resume cleanly after crashes. Supports named checkpoints, incremental diffs, TTL,
atomic writes, dead-letter capture, and an auto-checkpoint decorator.

Public API
----------
- CheckpointSession   : high-level orchestrator for one task's checkpoints
- Checkpoint          : dataclass for a saved checkpoint (state + metadata)
- CheckpointStore     : abstract storage backend
- FileCheckpointStore : JSON-file storage with atomic rename (default)
- @session.checkpointable : decorator that auto-saves after each step
- Exceptions          : CheckpointNotFound, CheckpointExpired, CheckpointCorrupt

Standard library only. No external runtime dependencies.
"""

from __future__ import annotations

import copy
import datetime as _dt
import functools
import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple, Union


__all__ = [
    "Checkpoint",
    "CheckpointSession",
    "CheckpointStore",
    "FileCheckpointStore",
    "CheckpointNotFound",
    "CheckpointExpired",
    "CheckpointCorrupt",
    "CheckpointDiff",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CheckpointError(Exception):
    """Base error for tiny_checkpoint."""


class CheckpointNotFound(CheckpointError):
    """Raised when a named checkpoint does not exist for a task."""

    def __init__(self, task_id: str, name: str) -> None:
        super().__init__(f"No checkpoint named {name!r} for task {task_id!r}")
        self.task_id = task_id
        self.name = name


class CheckpointExpired(CheckpointError):
    """Raised when a checkpoint is past its TTL and strict_expiry=True."""

    def __init__(self, task_id: str, name: str, expired_at: float) -> None:
        super().__init__(
            f"Checkpoint {name!r} for task {task_id!r} expired at {expired_at}"
        )
        self.task_id = task_id
        self.name = name
        self.expired_at = expired_at


class CheckpointCorrupt(CheckpointError):
    """Raised when a checkpoint file cannot be decoded."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


def _utcnow() -> float:
    """Return current UTC time as a POSIX timestamp."""
    return time.time()


def _iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc).isoformat()


@dataclass
class Checkpoint:
    """A single checkpoint: full state plus metadata.

    Attributes:
        task_id    : Owning task identifier.
        name       : Unique checkpoint name within the task.
        state      : Arbitrary JSON-serializable state dict.
        step       : Optional step counter for incremental workflows.
        created_at : POSIX timestamp the checkpoint was written.
        description: Optional human-readable note.
        tags       : List of free-form tags.
        parent     : Optional name of the checkpoint this one was derived from.
        checkpoint_id: Stable unique id (uuid4 hex).
    """

    task_id: str
    name: str
    state: Dict[str, Any]
    created_at: float = field(default_factory=_utcnow)
    step: Optional[int] = None
    description: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    parent: Optional[str] = None
    checkpoint_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    extra: Dict[str, Any] = field(default_factory=dict)

    # -- serialization ----------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        d = asdict(self)
        # asdict already recurses; ensure shallow copy of mutable defaults
        d["state"] = copy.deepcopy(self.state)
        d["tags"] = list(self.tags)
        d["extra"] = dict(self.extra)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Checkpoint":
        """Inverse of :meth:`to_dict`."""
        return cls(
            task_id=str(d["task_id"]),
            name=str(d["name"]),
            state=copy.deepcopy(dict(d.get("state", {}))),
            created_at=float(d.get("created_at", _utcnow())),
            step=d.get("step"),
            description=d.get("description"),
            tags=list(d.get("tags", [])),
            parent=d.get("parent"),
            checkpoint_id=str(d.get("checkpoint_id", uuid.uuid4().hex)),
            extra=dict(d.get("extra", {})),
        )

    # -- convenience ------------------------------------------------------

    @property
    def created_at_iso(self) -> str:
        return _iso(self.created_at)

    @property
    def age_seconds(self) -> float:
        return max(0.0, _utcnow() - self.created_at)

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return non-state metadata for inspection."""
        return {
            "task_id": self.task_id,
            "name": self.name,
            "step": self.step,
            "created_at": self.created_at,
            "created_at_iso": self.created_at_iso,
            "description": self.description,
            "tags": list(self.tags),
            "parent": self.parent,
            "checkpoint_id": self.checkpoint_id,
            "extra": dict(self.extra),
        }


@dataclass
class CheckpointDiff:
    """Result of comparing two checkpoints.

    All three lists contain dot-notation paths into the state dict.
    """

    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)
    unchanged: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "added": list(self.added),
            "removed": list(self.removed),
            "changed": list(self.changed),
            "unchanged": int(self.unchanged),
        }

    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


# ---------------------------------------------------------------------------
# Storage backends
# ---------------------------------------------------------------------------


class CheckpointStore:
    """Abstract storage backend for checkpoints.

    Implementations must be safe to call from multiple threads.
    """

    def write(self, cp: Checkpoint) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def read(self, task_id: str, name: str) -> Checkpoint:  # pragma: no cover
        raise NotImplementedError

    def exists(self, task_id: str, name: str) -> bool:  # pragma: no cover
        raise NotImplementedError

    def delete(self, task_id: str, name: str) -> None:  # pragma: no cover
        raise NotImplementedError

    def list(self, task_id: str) -> List[str]:  # pragma: no cover
        raise NotImplementedError


class InMemoryCheckpointStore(CheckpointStore):
    """Thread-safe in-process storage. Useful for tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: Dict[Tuple[str, str], Checkpoint] = {}

    def write(self, cp: Checkpoint) -> None:
        with self._lock:
            self._data[(cp.task_id, cp.name)] = cp

    def read(self, task_id: str, name: str) -> Checkpoint:
        with self._lock:
            cp = self._data.get((task_id, name))
            if cp is None:
                raise CheckpointNotFound(task_id, name)
            return cp

    def exists(self, task_id: str, name: str) -> bool:
        with self._lock:
            return (task_id, name) in self._data

    def delete(self, task_id: str, name: str) -> None:
        with self._lock:
            self._data.pop((task_id, name), None)

    def list(self, task_id: str) -> List[str]:
        with self._lock:
            return sorted(n for (t, n) in self._data.keys() if t == task_id)


class FileCheckpointStore(CheckpointStore):
    """JSON-file storage with atomic writes.

    Layout::

        <root>/<task_id>/<name>.json
        <root>/<task_id>/.index.json   (optional index cache)
    """

    INDEX_FILENAME = ".index.json"

    def __init__(self, root: Union[str, os.PathLike]) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # -- path helpers -----------------------------------------------------

    def _task_dir(self, task_id: str) -> Path:
        # Guard against path traversal.
        safe = task_id.replace("..", "_").replace("/", "_").replace("\\", "_")
        d = self.root / safe
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _path(self, task_id: str, name: str) -> Path:
        safe = name.replace("..", "_").replace("/", "_").replace("\\", "_")
        return self._task_dir(task_id) / f"{safe}.json"

    # -- CRUD -------------------------------------------------------------

    def write(self, cp: Checkpoint) -> None:
        with self._lock:
            target = self._path(cp.task_id, cp.name)
            payload = json.dumps(cp.to_dict(), ensure_ascii=False, sort_keys=True)
            # Atomic write: temp file in same dir + rename.
            fd, tmp_name = tempfile.mkstemp(
                prefix=".cp_", suffix=".tmp", dir=str(self._task_dir(cp.task_id))
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_name, target)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            self._refresh_index(cp.task_id)

    def read(self, task_id: str, name: str) -> Checkpoint:
        path = self._path(task_id, name)
        if not path.exists():
            raise CheckpointNotFound(task_id, name)
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CheckpointCorrupt(
                f"Checkpoint {name!r} for task {task_id!r} is corrupt: {exc}"
            ) from exc
        except OSError as exc:
            raise CheckpointCorrupt(
                f"Failed to read checkpoint {name!r}: {exc}"
            ) from exc
        return Checkpoint.from_dict(data)

    def exists(self, task_id: str, name: str) -> bool:
        return self._path(task_id, name).exists()

    def delete(self, task_id: str, name: str) -> None:
        with self._lock:
            path = self._path(task_id, name)
            if path.exists():
                path.unlink()
            self._refresh_index(task_id)

    def list(self, task_id: str) -> List[str]:
        d = self._task_dir(task_id)
        names: List[str] = []
        for p in d.glob("*.json"):
            if p.name == self.INDEX_FILENAME:
                continue
            names.append(p.stem)
        return sorted(names)

    # -- index cache (best-effort; not authoritative) --------------------

    def _refresh_index(self, task_id: str) -> None:
        """Refresh an optional index file. Failures here are non-fatal."""
        try:
            index_path = self._task_dir(task_id) / self.INDEX_FILENAME
            names = self.list(task_id)
            tmp = index_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps({"task_id": task_id, "names": names, "at": _utcnow()}),
                encoding="utf-8",
            )
            os.replace(tmp, index_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Diff helpers (public-ish, used by CheckpointSession)
# ---------------------------------------------------------------------------


def _flatten(obj: Any, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested dict/list using dot-notation, lists by integer index."""
    out: Dict[str, Any] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (Mapping, list)):
                out.update(_flatten(v, key))
            else:
                out[key] = v
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            key = f"{prefix}.{i}" if prefix else str(i)
            if isinstance(v, (Mapping, list)):
                out.update(_flatten(v, key))
            else:
                out[key] = v
    else:
        out[prefix] = obj
    return out


def diff_states(a: Mapping[str, Any], b: Mapping[str, Any]) -> CheckpointDiff:
    """Return a :class:`CheckpointDiff` between two state dicts."""
    fa = _flatten(a)
    fb = _flatten(b)
    keys = set(fa.keys()) | set(fb.keys())
    added: List[str] = []
    removed: List[str] = []
    changed: List[str] = []
    unchanged = 0
    for k in sorted(keys):
        if k not in fa:
            added.append(k)
        elif k not in fb:
            removed.append(k)
        elif fa[k] != fb[k]:
            changed.append(k)
        else:
            unchanged += 1
    return CheckpointDiff(added=added, removed=removed, changed=changed, unchanged=unchanged)


# ---------------------------------------------------------------------------
# High-level session
# ---------------------------------------------------------------------------


_DEFAULT_TTL: Optional[float] = None


class CheckpointSession:
    """Manages checkpoints for a single long-running task.

    A *task* is one logical agent run (e.g. ``"bounty-hunt-123"``). Within a task,
    you can save many named checkpoints, list them, diff them, expire them, and
    resume from any one.

    Args:
        task_id     : Unique identifier for this task.
        storage_dir : Directory where checkpoints are persisted. Defaults to
            ``./.tiny_checkpoints``.
        ttl         : Optional seconds-until-expiry applied to every save.
        store       : Optional pre-built :class:`CheckpointStore`. If omitted a
            :class:`FileCheckpointStore` rooted at ``storage_dir`` is created.
        strict_ttl  : If True, :meth:`load` raises :class:`CheckpointExpired`
            when the checkpoint is past TTL. If False (default), expired
            checkpoints load with a warning attribute set on the result.
        clock       : Optional callable returning current POSIX time. Useful for
            deterministic tests.
    """

    def __init__(
        self,
        task_id: str,
        storage_dir: Union[str, os.PathLike] = "./.tiny_checkpoints",
        ttl: Optional[float] = _DEFAULT_TTL,
        store: Optional[CheckpointStore] = None,
        strict_ttl: bool = False,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if not task_id:
            raise ValueError("task_id must be non-empty")
        self.task_id = task_id
        self.ttl = ttl
        self.strict_ttl = strict_ttl
        self._clock = clock or _utcnow
        self._lock = threading.RLock()
        self.store: CheckpointStore = store or FileCheckpointStore(storage_dir)
        # Cache last state for incremental diffs.
        self._last_state: Optional[Dict[str, Any]] = None
        self._auto_counter = 0

    # -- core API --------------------------------------------------------

    def save(
        self,
        name: str,
        state: Mapping[str, Any],
        description: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        step: Optional[int] = None,
        parent: Optional[str] = None,
        incremental: bool = False,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Checkpoint:
        """Save a checkpoint.

        Args:
            name         : Unique checkpoint name within the task.
            state        : Arbitrary JSON-serializable mapping.
            description  : Optional human-readable note.
            tags         : Optional iterable of tags.
            step         : Optional step counter.
            parent       : Optional name of the checkpoint this derives from.
            incremental  : If True, store only the diff vs the previous save
                for this session. The original state is reconstructed on load
                by walking the parent chain.
            extra        : Arbitrary metadata dict to attach to the checkpoint.

        Returns:
            The :class:`Checkpoint` that was persisted.
        """
        if not name:
            raise ValueError("name must be non-empty")
        with self._lock:
            base_state: Dict[str, Any] = dict(state)
            payload_state: Dict[str, Any]
            payload_extra: Dict[str, Any] = dict(extra) if extra else {}

            if incremental and self._last_state is not None:
                d = diff_states(self._last_state, base_state)
                payload_state = {
                    "added": d.added,
                    "removed": d.removed,
                    "changed": d.changed,
                    "snapshot": _maybe_snapshot(base_state, d),
                }
                payload_extra["__incremental__"] = True
                payload_extra["__base_keys__"] = list(base_state.keys())
            else:
                payload_state = dict(base_state)

            cp = Checkpoint(
                task_id=self.task_id,
                name=name,
                state=payload_state,
                created_at=self._clock(),
                step=step,
                description=description,
                tags=list(tags) if tags else [],
                parent=parent,
                extra=payload_extra,
            )
            self.store.write(cp)
            self._last_state = copy.deepcopy(base_state)
            return cp

    def load(self, name: str, strict_ttl: Optional[bool] = None) -> Checkpoint:
        """Load a checkpoint by name.

        Returns the :class:`Checkpoint`. Incremental diffs are merged against
        their parents so callers always see the full reconstructed state.

        Raises:
            CheckpointNotFound: when the name is unknown.
            CheckpointExpired : when past TTL and ``strict_ttl`` is True.
            CheckpointCorrupt : when the stored JSON cannot be decoded.
        """
        cp = self.store.read(self.task_id, name)
        full_state = self._reconstruct(cp)
        object.__setattr__(cp, "state", full_state)

        strict = self.strict_ttl if strict_ttl is None else strict_ttl
        if self.ttl is not None:
            age = (self._clock() - cp.created_at)
            if age > self.ttl:
                if strict:
                    raise CheckpointExpired(self.task_id, name, cp.created_at + self.ttl)
                cp.extra["__expired__"] = True
                cp.extra["__age_seconds__"] = age
        return cp

    def exists(self, name: str) -> bool:
        return self.store.exists(self.task_id, name)

    def delete(self, name: str) -> None:
        """Delete a checkpoint. Missing checkpoints are ignored."""
        self.store.delete(self.task_id, name)

    def list(self) -> List[Checkpoint]:
        """Return all checkpoints for this task, sorted by name."""
        out: List[Checkpoint] = []
        for name in self.store.list(self.task_id):
            try:
                out.append(self.load(name))
            except CheckpointCorrupt:
                # Skip broken entries but keep listing the rest.
                continue
        return out

    def list_names(self) -> List[str]:
        return self.store.list(self.task_id)

    def diff(self, name_a: str, name_b: str) -> CheckpointDiff:
        """Return a :class:`CheckpointDiff` between two named checkpoints."""
        a = self.load(name_a).state
        b = self.load(name_b).state
        return diff_states(a, b)

    def save_dead_letter(
        self,
        state: Mapping[str, Any],
        error: str,
        name: Optional[str] = None,
        step: Optional[int] = None,
        tags: Optional[Iterable[str]] = None,
    ) -> Checkpoint:
        """Save a *dead-letter* checkpoint capturing failed state.

        Always overwrites: there is at most one dead-letter per task. The error
        message is recorded in ``extra['error']`` and the tag ``dead_letter``
        is added automatically.
        """
        dl_name = name or "dead_letter"
        merged_tags = list(tags or []) + ["dead_letter"]
        # Overwrite if it already exists.
        if self.store.exists(self.task_id, dl_name):
            self.store.delete(self.task_id, dl_name)
        return self.save(
            name=dl_name,
            state=dict(state),
            description=f"Dead-letter: {error}",
            tags=merged_tags,
            step=step,
            extra={"error": error, "dead_letter": True},
        )

    def load_dead_letter(self) -> Optional[Checkpoint]:
        """Return the dead-letter checkpoint if one exists, else ``None``."""
        if not self.store.exists(self.task_id, "dead_letter"):
            return None
        return self.load("dead_letter")

    # -- decorator --------------------------------------------------------

    def checkpointable(
        self,
        name_prefix: str = "step",
        tags: Optional[Iterable[str]] = None,
        incremental: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: auto-save a checkpoint after each decorated function call.

        The decorated function must accept a ``state`` keyword argument (or a
        positional ``dict`` named ``state``) and return either ``None`` or a
        mapping that becomes the new checkpointed state.

        Example::

            @session.checkpointable(name_prefix="agent")
            def run_step(state: dict, n: int) -> dict:
                state["step"] = n
                return state
        """
        base_tags = list(tags or [])

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                # Resolve the state argument by name first, else first dict.
                state: Optional[Dict[str, Any]] = None
                if "state" in kwargs and isinstance(kwargs["state"], dict):
                    state = dict(kwargs["state"])
                else:
                    for a in args:
                        if isinstance(a, dict):
                            state = dict(a)
                            break

                if state is None:
                    state = {}

                result = fn(*args, **kwargs)
                new_state: Dict[str, Any]
                if result is None:
                    new_state = state
                elif isinstance(result, Mapping):
                    new_state = dict(result)
                elif isinstance(result, dict):
                    new_state = result
                else:
                    # Non-dict return: tuck into a sentinel key but keep state.
                    new_state = dict(state)
                    new_state["__last_return__"] = result

                with self._lock:
                    self._auto_counter += 1
                    step_num = self._auto_counter
                    cp_name = f"{name_prefix}_{step_num:04d}"
                    self.save(
                        name=cp_name,
                        state=new_state,
                        step=step_num,
                        tags=base_tags + ["auto"],
                        incremental=incremental,
                        extra={"function": getattr(fn, "__qualname__", fn.__name__)},
                    )

                # Return the new state so callers can chain.
                return new_state

            return wrapper

        return decorator

    # -- internals --------------------------------------------------------

    def _reconstruct(self, cp: Checkpoint) -> Dict[str, Any]:
        """Walk parent chain to reconstruct full state from incremental diffs."""
        extra = cp.extra or {}
        if not extra.get("__incremental__"):
            return copy.deepcopy(cp.state)

        # Reconstruct by applying this diff over its parent (recursively).
        if cp.parent:
            parent = self.store.read(self.task_id, cp.parent)
            base = self._reconstruct(parent)
        else:
            base = {}

        snap = cp.state.get("snapshot", {}) if isinstance(cp.state, dict) else {}
        base.update(snap)

        # Removed/added/changed arrays are informational; the snapshot already
        # carries the authoritative merged view.
        return copy.deepcopy(base)


def _maybe_snapshot(state: Mapping[str, Any], d: CheckpointDiff) -> Dict[str, Any]:
    """Materialise the snapshot for an incremental save.

    We keep the full merged snapshot here so reads are O(1); the diff arrays
    remain in ``state`` for introspection. ``d`` is accepted for future
    optimisation (e.g. storing only changed leaves) but unused today.
    """
    return dict(state)


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


def now() -> float:
    """Return current UTC POSIX timestamp. Re-exported for convenience."""
    return _utcnow()


def iso(ts: float) -> str:
    """Format a POSIX timestamp as ISO-8601 UTC."""
    return _iso(ts)