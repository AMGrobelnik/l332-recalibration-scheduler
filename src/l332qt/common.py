"""Shared pieces: config, paired chips and seeds, calibration of the error scales, tuning runs."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import yaml
from l332qt import device as D
from l332qt.snake import Problem, Snake

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

ARM_CODES = {
    name: i
    for i, name in enumerate(
        [
            "start",
            "a0",
            "rerun_det",
            "rerun_hop",
            "A1",
            "A2",
            "A3",
            "B1",
            "B2",
            "B3",
            "B4",
            "var",
            "S1",
            "SA",
            "SAw",
            "SR",
            "SP",
            "SF1",
            "SF2",
            "Sref2",
            "Sref3",
            "scale",
            "drift",
            "E2",
            "rand_pick",
        ]
    )
}


def load_config(path: Path | None = None) -> dict:
    return yaml.safe_load((path or ROOT / "config.yaml").read_text())


@cache
def layout(d: int) -> D.Layout:
    return D.build_layout(d)


def rng(chip: int, d: int, arm: str, *extra: int) -> np.random.Generator:
    """Independent, reproducible stream for (chip, distance, arm, extra...)."""
    return np.random.default_rng([chip, d, ARM_CODES[arm], *extra])


def chip_for(chip: int, d: int) -> D.Chip:
    """The simulated chip; identical for every method and experiment (pairing)."""
    return D.sample_chip(layout(d).N, np.random.default_rng([chip, d]))


def ler_seed(chip: int, d: int, event: int = 0) -> int:
    """Shot seed shared by every arm evaluated on (chip, d, event)."""
    return 100_003 * chip + 1_009 * d + 7 * event + 1


def attr_seed(chip: int, d: int, tag: int = 0) -> int:
    return 7_919 * chip + 31 * d + 104_729 * tag + 5


def problem(chip: int, d: int, scales: dict[str, float]) -> Problem:
    return Problem(layout(d), chip_for(chip, d), scales)


def tune(
    prob: Problem,
    scope: int,
    start: int,
    gen: np.random.Generator,
    idx0: np.ndarray | None = None,
    *,
    budget: float = np.inf,
    snake_cfg: dict | None = None,
    max_sweeps: int | None = None,
) -> Snake:
    """A full Snake run from scratch: one thread from `start`, then sweeps until converged."""
    sc = snake_cfg or {}
    s = Snake(
        prob,
        prob.initial_idx() if idx0 is None else idx0,
        budget=budget,
        rng=gen,
        hop_factor=sc.get("hop_factor", 0.5),
        radius=sc.get("radius", 30),
    )
    s.thread(start, scope)
    s.run(
        prob.centres(scope, start),
        scope,
        until="converged",
        max_sweeps=max_sweeps or sc.get("max_sweeps", 40),
    )
    return s


def mean_errors(prob: Problem, idx: np.ndarray) -> dict[str, float]:
    e1, ecz, eid = prob.split(prob.gate_errors(idx))
    return {
        "sq": float(e1.mean()),
        "cz": float(ecz.mean()),
        "idle": float(eid[prob.lay.is_data].mean()),
    }


def calibrate(cfg: dict) -> dict:
    """Scale sq/cz/idle errors so that tuned calibration chips match the Willow targets."""
    path = RESULTS / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())
    c = cfg["calibration"]
    d, targets = c["distance"], cfg["targets"]
    scales = {k: 1.0 for k in targets}
    hist = []
    for _ in range(c["iterations"]):
        ms = []
        for chip in c["chips"]:
            p = problem(chip, d, scales)
            g = rng(chip, d, "a0")
            s = tune(
                p,
                cfg["snake"]["scope"],
                int(rng(chip, d, "start").integers(p.nvar)),
                g,
                snake_cfg=cfg["snake"],
            )
            ms.append(mean_errors(p, s.idx))
        avg = {k: float(np.mean([m[k] for m in ms])) for k in scales}
        hist.append({"scales": dict(scales), "means": avg})
        scales = {k: scales[k] * targets[k] / avg[k] for k in scales}
    out = {"scales": scales, "history": hist}
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def changed(a: np.ndarray, b: np.ndarray) -> int:
    return int((np.asarray(a) != np.asarray(b)).sum())
