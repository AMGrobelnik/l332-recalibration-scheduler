"""The chip's starting tune before the day starts (`stream.init`).

* `plain`: one Snake run from the default start (`online.initial_state`);
* `plain_ms` (the report's): the plain multi-start, Snake from the default start and from
  `init_seeds` random starts, the candidate of lowest physical cost kept (the first of a tie).

The chosen state is the chip's calibration for the whole run; nothing is charged to the downtime.
With `init_dir` (`l332qt.scan` sets it to `<out>/init`) a state is computed once per (chip,
distance, init, config) and kept on disk under a file lock, so worker processes share it.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from l332qt import common as C
from l332qt import online as O
from l332qt import run_store as RS

INITS = ("plain", "plain_ms")
DEFAULT_SEEDS = 4
TAG_RS = 9102  # generator stream of the random starts
SELECTION_EVENT = 900_003  # part of the cache name of every stored state
COLUMNS = ("init", "init_wall_s", "init_snake_runs", "init_choice")


@dataclass(frozen=True)
class InitState:
    idx: np.ndarray
    start: int
    init: str
    wall_s: float  # NaN: not measured
    snake_runs: int
    choice: str  # "plain", "default" or "seed<s>"


def init_options(st: dict) -> tuple[str, int]:
    """(init, number of random starts) of a stream block, validated."""
    init = st.get("init", "plain")
    if init not in INITS:
        raise ValueError(f"stream.init must be one of {INITS}, not {init!r}")
    k = st.get("init_seeds", DEFAULT_SEEDS)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"stream.init_seeds must be an integer >= 1, not {k!r}")
    return init, k


def random_seed_tune(prob, chip: int, d: int, s: int, snake_cfg: dict) -> tuple[np.ndarray, int]:
    """Plain Snake from the random initial frequencies of seed `s`: tuned indices, start qubit."""
    gen = np.random.default_rng([chip, d, TAG_RS, s])
    idx0 = prob.random_idx(gen)
    start = int(gen.integers(prob.nvar))
    idx = C.tune(prob, snake_cfg["scope"], start, gen, idx0, snake_cfg=snake_cfg).idx.copy()
    return idx, start


def compute(init: str, chip: int, d: int, scales: dict, snake_cfg: dict, *, k: int) -> InitState:
    t0 = time.perf_counter()
    if init == "plain":
        idx, start = O.initial_state(chip, d, scales, snake_cfg, 0)
        return InitState(idx, start, init, time.perf_counter() - t0, 1, "plain")
    prob = C.problem(chip, d, scales)
    cands = [("default", *O.initial_state(chip, d, scales, snake_cfg, 0))]
    cands += [(f"seed{s}", *random_seed_tune(prob, chip, d, s, snake_cfg)) for s in range(k)]
    best = int(np.argmin([prob.phys_cost(c[1]) for c in cands]))
    name, idx, start = cands[best]
    return InitState(idx.copy(), start, init, time.perf_counter() - t0, k + 1, name)


def _name(init: str, chip: int, d: int, scales: dict, cfg: dict, k: int) -> str:
    key = {"init": init, "k": k, "scales": scales, "snake": cfg["snake"],
           "attr_shots": cfg["attr_shots"][d], "shots": cfg["shots"][d], "event": SELECTION_EVENT}
    return f"init-{init}-chip{chip}-d{d}-{RS.digest(key)[:12]}.json"


def _dump(state: InitState) -> str:
    return json.dumps({
        "idx": state.idx.tolist(), "dtype": str(state.idx.dtype), "start": state.start,
        "init": state.init, "wall_s": state.wall_s, "snake_runs": state.snake_runs,
        "choice": state.choice,
    })


def _load(path: Path) -> InitState:
    try:
        r = json.loads(path.read_text())
        return InitState(np.array(r["idx"], dtype=r["dtype"]), int(r["start"]), r["init"],
                         float(r["wall_s"]), int(r["snake_runs"]), r["choice"])
    except (OSError, ValueError, KeyError) as err:
        raise RuntimeError(f"cannot read the cached initial state {path}: {err}") from err


_MEMO: dict[str, InitState] = {}


def init_state(cfg: dict, chip: int, d: int, scales: dict) -> InitState:
    """The starting state of a chip under `stream.init`, from `cfg["init_dir"]` when it is set
    (computed into it once), else computed in this process once per config."""
    from l332qt import stream as SM  # lazy: stream imports this module

    init, k = init_options(SM.settings(cfg))
    name = _name(init, chip, d, scales, cfg, k)
    folder = cfg.get("init_dir")
    if not folder:
        if init == "plain":
            idx, start = O.initial_state(chip, d, scales, cfg["snake"], 0)
            return InitState(idx, start, init, math.nan, 1, "plain")
        if name not in _MEMO:
            _MEMO[name] = compute(init, chip, d, scales, cfg["snake"], k=k)
        s = _MEMO[name]
        return InitState(s.idx.copy(), s.start, s.init, s.wall_s, s.snake_runs, s.choice)
    path = Path(folder) / name
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                return _load(path)
            state = compute(init, chip, d, scales, cfg["snake"], k=k)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(_dump(state))
            os.replace(tmp, path)
    except OSError as err:
        raise RuntimeError(f"cannot cache the initial state in {folder}: {err}") from err
    return state


def row_fields(state: InitState) -> dict:
    """The columns that record how a run's chip was initialised."""
    return {"init": state.init, "init_wall_s": state.wall_s, "init_snake_runs": state.snake_runs,
            "init_choice": state.choice}
