"""Crash-safe store of finished runs: one JSON line per run, appended, flushed and fsynced.

The runner (`scan.Runner`) appends a run's rows the moment the run finishes, so an
interrupted process loses only runs still in flight. The final tables are rebuilt from the store,
for an uninterrupted run and a resumed one alike, which makes the two byte-identical.

Folder layout (inside the runner's `--out`):

* `runs.jsonl`: one line per finished run, `{"v": 1, "phase": str, "key": str, "rows": [...]}`.
  `key` is the sha256 of everything that defines the run; `rows` are its row dicts (NaN and
  Infinity written as JSON allows them, numpy scalars as plain numbers).
* `manifest.json`: `{"v": 1, "config_hash": str, "label": str}` of the grid that wrote the runs.

A torn last line (killed mid-write) is dropped on load and truncated away before appending.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

RUNS_FILE = "runs.jsonl"
MANIFEST_FILE = "manifest.json"


class RunStoreError(RuntimeError):
    """"""


def _plain(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"cannot store {type(x).__name__}")


def digest(obj: Any) -> str:
    """sha256 of the canonical JSON of `obj` (keys sorted, NaN kept, unknown types by `str`)."""
    text = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def run_key(phase: str, identity: str) -> str:
    return hashlib.sha256(f"{phase}\n{identity}".encode()).hexdigest()


class RunStore:
    """Finished runs of one runner folder. Open with `RunStore.open`."""

    def __init__(self, folder: Path, runs: dict[str, dict], *, config_hash: str) -> None:
        self.folder = folder
        self.path = folder / RUNS_FILE
        self.config_hash = config_hash
        self._runs = runs

    @classmethod
    def open(
        cls, folder: Path, *, config_hash: str, label: str, resume: bool = False,
        readonly: bool = False,
    ) -> RunStore:
        """Open the store of `folder`. With saved runs on disk: refuse unless `resume` or
        `readonly` (analyse-only), and refuse always if they came from another grid."""
        path = folder / RUNS_FILE
        runs = cls._load(path) if path.exists() else {}
        manifest = folder / MANIFEST_FILE
        if runs:
            if not (resume or readonly):
                raise RunStoreError(
                    f"{folder} already holds {len(runs)} saved runs; pass --resume to continue "
                    "them, --analyse-only to rebuild the tables, or choose an empty --out"
                )
            saved = cls._manifest_hash(manifest)
            if saved != config_hash:
                raise RunStoreError(
                    f"{folder} was written by a different grid config (hash {saved}, now "
                    f"{config_hash}); resuming would mix two experiments. Restore the config "
                    "or use a new --out"
                )
        elif not readonly:
            folder.mkdir(parents=True, exist_ok=True)
            cls._write_manifest(manifest, config_hash, label)
        elif not runs:
            raise RunStoreError(f"{folder} holds no saved runs to analyse")
        store = cls(folder, runs, config_hash=config_hash)
        if runs and not readonly:
            store._heal()
        return store

    @classmethod
    def peek(cls, folder: Path) -> RunStore:
        """The finished runs of `folder` for reading only: no manifest check, nothing written
        or healed (a torn last line is skipped). Used to seed another folder from it."""
        path = folder / RUNS_FILE
        if not path.exists():
            raise RunStoreError(f"{folder} holds no saved runs")
        return cls(folder, cls._load(path), config_hash="")

    def phase_of(self, key: str) -> str | None:
        rec = self._runs.get(key)
        return None if rec is None else str(rec["phase"])

    @staticmethod
    def _manifest_hash(path: Path) -> str:
        try:
            return str(json.loads(path.read_text())["config_hash"])
        except (OSError, ValueError, KeyError) as err:
            raise RunStoreError(f"cannot read {path} (runs without a manifest): {err}") from err

    @staticmethod
    def _write_manifest(path: Path, config_hash: str, label: str) -> None:
        try:
            path.write_text(json.dumps({"v": 1, "config_hash": config_hash, "label": label}))
        except OSError as err:
            raise RunStoreError(f"cannot write {path}: {err}") from err

    @staticmethod
    def _load(path: Path) -> dict[str, dict]:
        runs: dict[str, dict] = {}
        try:
            lines = path.read_bytes().split(b"\n")
        except OSError as err:
            raise RunStoreError(f"cannot read {path}: {err}") from err
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                runs[rec["key"]] = rec
            except (ValueError, KeyError) as err:
                if i >= len(lines) - 2:  # a torn last line: the run in flight at the kill
                    logger.warning("{}: dropping torn last line", path)
                    continue
                raise RunStoreError(f"{path} line {i + 1} is corrupt: {err}") from err
        return runs

    def _heal(self) -> None:
        """Cut a torn tail so the next append starts on a fresh line."""
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            with self.path.open("r+b") as fh:
                fh.truncate(cut)
                fh.flush()
                os.fsync(fh.fileno())

    def __len__(self) -> int:
        return len(self._runs)

    def __contains__(self, key: str) -> bool:
        return key in self._runs

    def get(self, key: str) -> list[dict] | None:
        rec = self._runs.get(key)
        return None if rec is None else rec["rows"]

    def put(self, phase: str, key: str, rows: list[dict]) -> list[dict]:
        """Append the run, flush and fsync, return its rows as they read back from disk."""
        try:
            line = json.dumps({"v": 1, "phase": phase, "key": key, "rows": rows}, default=_plain)
        except (TypeError, ValueError) as err:
            raise RunStoreError(f"cannot serialise run {key[:12]}: {err}") from err
        try:
            with self.path.open("ab") as fh:
                fh.write(line.encode() + b"\n")
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as err:
            raise RunStoreError(f"cannot append to {self.path}: {err}") from err
        rec = json.loads(line)
        self._runs[key] = rec
        return rec["rows"]
