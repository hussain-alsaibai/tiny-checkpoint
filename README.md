# tiny-checkpoint

> Zero-dependency checkpoint / suspend / resume for long-running AI agents.

`tiny-checkpoint` gives any Python agent loop the ability to **save state at
arbitrary points**, **resume cleanly after a crash**, **diff snapshots**, and
**capture dead-letter state when something goes wrong**. No databases, no
network calls, no third-party packages — just the standard library and a JSON
file per checkpoint.

It is part of the [`tiny-*`](https://github.com/hussain-alsaibai) ecosystem of
small, composable building blocks for AI agent runtimes.

---

## Why?

Long-running AI agents (bounty hunters, browser automation, code migrators,
data pipelines) routinely run for minutes or hours. Things that bite:

- **Crashes** — process killed, OOM, network drop, dependency bug.
- **Re-running from scratch** is wasteful and sometimes unsafe (idempotency
  violations, side effects in external systems).
- **Observability** — you want to look back at "what did the agent know at
  step 17?" without digging through logs.
- **Human-in-the-loop** — you want to pause, inspect, and resume.

`tiny-checkpoint` solves these with one tiny, well-tested file.

---

## Features

- 🧠 **State checkpointing** — save any JSON-serializable dict at any time.
- 🏷️ **Named checkpoints** — many checkpoints per task (`"before_search"`,
  `"after_step_5"`, etc.).
- 🔁 **Resume from checkpoint** — restore full state and continue execution.
- 🤖 **Auto-checkpoint decorator** — `@session.checkpointable()` saves after
  every step.
- 🧬 **Incremental diffs** — store only the changed leaves to save space.
- ⏰ **TTL / expiry** — checkpoints auto-expire after a configurable window.
- 🛡️ **Atomic JSON writes** — temp file + `os.replace`, so a crash mid-write
  never produces a corrupt checkpoint.
- 🪦 **Dead-letter checkpoints** — capture failed state with the original
  error message before the agent dies.
- 🔍 **Checkpoint diffs** — compare two snapshots and see what changed using
  dot-notation paths.
- 🧵 **Thread-safe** — `RLock` guards the session; the file store serializes
  per-task.
- 🔌 **Swappable storage** — `CheckpointStore` is an abstract base; the default
  `FileCheckpointStore` writes to disk but you can plug in Redis, S3, SQLite,
  etc.
- 🪶 **Zero dependencies** — Python 3.8+, standard library only.

---

## Installation

```bash
pip install tiny-checkpoint
```

Or just copy `tiny_checkpoint.py` into your project — it's a single file.

---

## Quick start

```python
from tiny_checkpoint import CheckpointSession

# 1. Create a session for one logical task.
session = CheckpointSession(
    task_id="bounty-hunt-123",
    storage_dir="./checkpoints",
    ttl=86400,  # 24 hours
)

# 2. Save a checkpoint manually before a risky operation.
session.save(
    name="before_search",
    state={
        "query": "buffer overflow in C++",
        "page": 1,
        "results": [],
        "tools_called": ["web_search", "read_file"],
    },
    description="About to call web_search",
    tags=["hunting", "step_3"],
)

# 3. Use the decorator to auto-save after every step.
@session.checkpointable(name_prefix="step")
def run_agent_step(state: dict, step_num: int) -> dict:
    state["step"] = step_num
    # ... your agent logic ...
    return state

state = run_agent_step({"history": []}, 1)
state = run_agent_step(state, 2)

# 4. Resume from a checkpoint after a crash / new session.
checkpoint = session.load("before_search")
print(checkpoint.state)         # full state restored
print(checkpoint.created_at)    # POSIX timestamp
print(checkpoint.metadata)      # tags, description, step, parent, ...

# 5. Diff two checkpoints.
diff = session.diff("step_0001", "step_0003")
print(diff.added, diff.changed, diff.removed)

# 6. Capture a dead-letter before crashing.
try:
    risky()
except Exception as exc:
    session.save_dead_letter(state=current_state, error=str(exc))
    raise
```

---

## Comparison

| Feature                                | tiny-checkpoint | LangGraph checkpointer | Ray checkpoint | dill/joblib |
| -------------------------------------- | :-------------: | :--------------------: | :------------: | :---------: |
| Zero dependencies                       | ✅ | ❌ (langgraph core)  | ❌ (Ray runtime) | ❌ (cloudpickle) |
| Single-file drop-in                     | ✅ | ❌ | ❌ | partial |
| JSON (human-readable) storage           | ✅ | ❌ (binary blobs) | ❌ | ✅ |
| Atomic crash-safe writes                | ✅ | depends on backend | ✅ | ❌ |
| Auto-checkpoint decorator               | ✅ | ✅ (via graph nodes) | ✅ | ❌ |
| Named checkpoints per task              | ✅ | ✅ | ✅ | manual |
| Incremental diff storage                | ✅ | ❌ | partial | ❌ |
| Built-in TTL / expiry                   | ✅ | ❌ | ❌ | ❌ |
| Dead-letter capture                     | ✅ | ❌ | ❌ | ❌ |
| Two-checkpoint diff                     | ✅ | ❌ | ❌ | ❌ |
| Thread-safe API                         | ✅ | ✅ | ✅ | ❌ |
| Pluggable storage backend               | ✅ | ✅ | ❌ | ❌ |
| Stdlib-only                             | ✅ | ❌ | ❌ | ❌ |
| Suitable for *arbitrary* state dicts    | ✅ | ✅ (state only) | ✅ (objects) | ✅ (objects) |
| Restores via pickling custom classes    | ❌ (JSON) | ✅ | ✅ | ✅ |

`tiny-checkpoint` is for the 90% case: your agent state is a JSON-serializable
dict, you want to survive crashes and resume in seconds, and you don't want
to install a runtime.

---

## API

### `CheckpointSession`

```python
CheckpointSession(
    task_id: str,
    storage_dir: str | os.PathLike = "./.tiny_checkpoints",
    ttl: float | None = None,
    store: CheckpointStore | None = None,
    strict_ttl: bool = False,
    clock: Callable[[], float] | None = None,
)
```

#### `session.save(name, state, description=None, tags=(), step=None, parent=None, incremental=False, extra=None) -> Checkpoint`

Persist a checkpoint.

- `name`         — unique within the task.
- `state`        — any JSON-serializable mapping.
- `description`  — free-text note.
- `tags`         — iterable of short string tags.
- `step`         — optional step counter.
- `parent`       — name of the checkpoint this derives from (used by `incremental`).
- `incremental`  — store only a diff vs the previous save in this session.
- `extra`        — arbitrary metadata dict.

Returns the `Checkpoint` that was persisted.

#### `session.load(name, strict_ttl=None) -> Checkpoint`

Load a checkpoint by name. Incremental diffs are reconstructed against their
parent chain, so the returned `state` is always the full merged dict.

#### `session.exists(name) -> bool`

#### `session.delete(name) -> None`

#### `session.list() -> list[Checkpoint]`

#### `session.list_names() -> list[str]`

#### `session.diff(name_a, name_b) -> CheckpointDiff`

Returns a `CheckpointDiff` with `added`, `removed`, `changed`, and
`unchanged` counts. All path lists use dot notation.

#### `session.save_dead_letter(state, error, name=None, step=None, tags=()) -> Checkpoint`

Always overwrites; the tag `dead_letter` is added automatically and the
error message is stored in `extra["error"]`.

#### `session.load_dead_letter() -> Checkpoint | None`

#### `session.checkpointable(name_prefix="step", tags=(), incremental=False)`

Decorator factory. Wraps a function so that:

1. The `state` kwarg (or first positional dict arg) is captured.
2. The function runs.
3. The returned mapping (or mutated input) is auto-saved as
   `<name_prefix>_NNNN`.
4. The new state is returned to the caller for chaining.

---

### `Checkpoint`

```python
@dataclass
class Checkpoint:
    task_id: str
    name: str
    state: dict
    created_at: float          # POSIX timestamp
    step: int | None
    description: str | None
    tags: list[str]
    parent: str | None
    checkpoint_id: str          # uuid4 hex
    extra: dict
```

- `.to_dict()` / `Checkpoint.from_dict(d)` — serialize.
- `.metadata` — everything **except** `state` (safe for logging).
- `.created_at_iso` — ISO-8601 UTC string.
- `.age_seconds` — seconds since creation (≥ 0).

---

### `CheckpointDiff`

```python
@dataclass
class CheckpointDiff:
    added: list[str]     # dot-paths present in B, missing in A
    removed: list[str]   # dot-paths present in A, missing in B
    changed: list[str]   # dot-paths whose value differs
    unchanged: int       # number of equal leaves
```

- `.to_dict()` — JSON-friendly form.
- `.is_empty()` — `True` when no changes, additions, or removals.

The standalone helper `diff_states(a, b)` is exported for use on plain dicts.

---

### Storage backends

```python
class CheckpointStore:
    def write(self, cp: Checkpoint) -> None: ...
    def read(self, task_id: str, name: str) -> Checkpoint: ...
    def exists(self, task_id: str, name: str) -> bool: ...
    def delete(self, task_id: str, name: str) -> None: ...
    def list(self, task_id: str) -> list[str]: ...
```

Two implementations ship with the library:

- **`FileCheckpointStore(root)`** — JSON files in `<root>/<task_id>/<name>.json`.
  Atomic writes via `tempfile.mkstemp` + `os.replace`. Maintains a best-effort
  `.index.json` cache for fast listing. Path-traversal safe.
- **`InMemoryCheckpointStore()`** — thread-safe, useful for tests and ephemeral
  workflows.

You can swap in your own (Redis, S3, SQLite, Postgres) by implementing the four
methods. The session doesn't care about the backend as long as it obeys the
contract.

---

### Exceptions

| Exception             | When                                                    |
| --------------------- | ------------------------------------------------------- |
| `CheckpointError`     | Base class. Catch this if you want to handle any error. |
| `CheckpointNotFound`  | `load()` called with an unknown name.                   |
| `CheckpointExpired`   | Checkpoint past TTL and `strict_ttl=True`.              |
| `CheckpointCorrupt`   | Stored JSON cannot be decoded.                          |

---

## Design notes

- **Single file** — `tiny_checkpoint.py` is intentionally one file so it can
  be vendored without thinking.
- **JSON, not pickle** — you can `cat` a checkpoint in any debugger. Custom
  Python objects are not supported; serialize them yourself.
- **RLock, not GIL** — every public method holds the session lock. The file
  store holds its own lock per write. Safe to share a session across threads.
- **Atomic writes** — every save goes through a temp file + `os.replace`,
  so a crash during write leaves either the old file or the new file, never
  a half-written one.
- **Incremental storage** — when enabled, each save stores the diff plus a
  snapshot of the merged state. Reads always return the merged view. The
  parent chain is walked on demand, so you can interleave full and
  incremental saves freely.
- **TTL is checked at load time** — the file is not auto-deleted. Pass
  `strict_ttl=True` to refuse expired checkpoints, or leave it `False` to
  load them with `__expired__` flagged in `extra`.

---

## Running the tests

```bash
git clone https://github.com/hussain-alsaibai/tiny-checkpoint
cd tiny-checkpoint
python -m pytest test_tiny_checkpoint.py -v
```

37 tests cover: dataclass round-tripping, both storage backends, session
basics, the decorator, TTL behaviour, incremental diffs, dead-letter capture,
concurrency, and metadata persistence.

---

## Ecosystem

Part of the [`tiny-*`](https://github.com/hussain-alsaibai) collection:

- `tiny-workflow` — async DAG orchestrator with retries and approval gates.
- `tiny-store` — key/value store.
- `tiny-idempotency` — exactly-once execution keys.
- `tiny-circuit` — circuit breakers.
- `tiny-policy` — guardrails.
- `tiny-eventbus` — pub/sub.
- `tiny-agent`, `tiny-agent-service`, `tiny-audit`, `tiny-budget`, …

Mix and match to build a runtime. `tiny-checkpoint` is the suspend / resume
primitive that ties them together.

---

## License

MIT — see [`LICENSE`](./LICENSE).