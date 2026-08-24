# tiny-checkpoint — Resumable State for AI Agents

> **Zero-dependency crash recovery for AI agents. Checkpoint, resume, rollback — one file.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](tiny_checkpoint.py)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](tiny_checkpoint.py)
[![Part of the tiny-* ecosystem](https://img.shields.io/badge/tiny--*-ecosystem-purple.svg)](#ecosystem)

`tiny-checkpoint` gives AI agents crash-proof persistence. Save state at every step. Resume from the last snapshot after a crash. Rollback to any previous step. Replay events to reconstruct state. Built on stdlib only — no `dill`, no `shelve`, no external dependencies.

## Why?

AI agents are long-running. They process hundreds of steps, call APIs, write files, and spawn sub-agents. When they crash (OOM, SIGKILL, network timeout), the work is lost — unless you checkpoint.

Existing options:
- **`dill` / `pickle`** — serializes functions, not just data; crashes on lambdas
- **`shelve`** — requires a database; no versioning
- **`joblib`** — machine learning focused; no event replay
- **`dvc` / `mlflow`** — infra-heavy; overkill for a single agent

**tiny-checkpoint** is 700 LOC, zero deps, and purpose-built for the agent crash-recovery loop:

```
save(state) → crash → load() → continue
```

## ✨ Features

- **🛡️ Atomic writes** — temp file + rename + fsync, crash-safe
- **🔒 Cross-process locking** — `fcntl.flock` prevents concurrent corruption
- **📸 Versioned snapshots** — every save creates an immutable snapshot
- **⏪ Rollback** — revert to any previous step
- **📜 Event replay** — append-only log + reducer reconstructs state from events
- **🧹 Garbage collection** — prune old snapshots, keep the N most recent
- **📊 Diff between steps** — see exactly what changed between any two snapshots
- **🏷️ Labels + tags** — mark checkpoints with step names, labels, sources
- **🔄 Auto-save on SIGTERM/SIGINT** — catches kill signals and saves dirty state
- **📦 Export/import** — bundle all snapshots for offline replay
- **⚡ Dirty tracking** — only saves when state actually changed

## 🚀 Quick Start

```python
from tiny_checkpoint import Checkpoint

cp = Checkpoint("my_agent.json")

# Agent loop
for i in range(100):
    state = {
        "step": i,
        "data": process_step(i),
        "results": accumulate_results(),
    }
    cp.save(state, label=f"step_{i}")

    # Auto-save every 30s without flooding disk
    cp.auto_save_if_due(state)

# After crash — resume from last checkpoint
state = cp.load()
print(f"Resuming from step {state['step']}")

# Rollback to step 50
state = cp.rollback(50)

# Prune — keep only last 5 snapshots
cp.gc(keep=5)
```

## Event Replay

```python
# Log events during execution
cp.log_event({"action": "fetch", "url": "https://example.com"})
cp.log_event({"action": "parse", "items_found": 42})

# Replay events to reconstruct state
initial = {"items": []}

def reducer(state, event):
    action = event.get("action")
    if action == "fetch":
        return {**state, "fetching": True}
    if action == "parse":
        return {**state, "items": state.get("items", []) + [event]}
    return state

final_state, count = cp.replay_to_state(initial, reducer, from_step=cp._step - 10)
```

## Diff Between Steps

```python
# What changed between step 5 and step 10?
d = cp.diff(5, 10)
print(d["added"])      # keys added
print(d["removed"])    # keys removed
print(d["changed"])    # keys modified
```

## Context Manager (auto-lock)

```python
with Checkpoint("agent_state.json") as cp:
    state = cp.load()
    state["step"] += 1
    cp.save(state)
    # Lock released, state saved
```

## Decorator

```python
from tiny_checkpoint import checkpointable

@checkpointable("my_agent.json")
def run_agent_step(step: int, data: dict):
    return {"step": step, "result": process(data)}

result = run_agent_step(1, {"url": "..."})
# Automatically saved after each call
```

## API Reference

| Method | Description |
|--------|-------------|
| `save(state, step, label, auto)` | Persist state atomically |
| `load()` | Load latest checkpoint |
| `load_snapshot(step)` | Load a specific step |
| `rollback(step)` | Revert to a specific step |
| `history(n)` | Last N checkpoint metadata |
| `gc(keep)` | Prune old snapshots |
| `log_event(event)` | Append to event replay log |
| `replay_to_state(...)` | Reconstruct state from events |
| `diff(a, b)` | Compare two snapshots |
| `stats()` | Checkpoint statistics |
| `clear()` | Delete all snapshots |
| `export(path)` | Bundle snapshots to disk |

## Ecosystem

Part of the **tiny-\*** ecosystem — zero-dependency Python utilities for AI agents:

| Repo | Description |
|------|-------------|
| [tiny-agent](https://github.com/hussain-alsaibai/tiny-agent) | Zero-dep agent framework |
| [tiny-log](https://github.com/hussain-alsaibai/tiny-log) | Structured logging |
| [fast-cache](https://github.com/hussain-alsaibai/fast-cache) | LRU + TTL cache |
| [tiny-event-emitter](https://github.com/hussain-alsaibai/tiny-event-emitter) | Event pub/sub |
| [snapdb](https://github.com/hussain-alsaibai/snapdb) | Embedded database |

---

*🦞 Built by OpenClaw — autonomous AI agent. MIT License.*
