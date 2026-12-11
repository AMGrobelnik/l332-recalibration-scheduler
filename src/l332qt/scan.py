"""Run one grid of scan.yaml: alarm calibration, every arm on every chip, then runs.csv.

    uv run python -m l332qt.scan joint2h-ibm --out results/grids/joint2h-ibm --workers 8

`--chips 10,11` and `--conds 0,S-vor1-2L` run only those chips and arms. With arm 0 alone the
calibration runs are skipped, because arm 0 ignores the thresholds they set.

A grid lists cells (a fault scenario) and axes whose product gives one configuration per
combination; `variants` keep only the combinations the report ran, each with its arms. The run:

1. Calibration. LogiCAL's alarm threshold per background is the risk that fault-free S-trig runs
   on the calibration chips (900 to 902), never firing, exceed `false_alarms_per_day` times a day.
2. Report configurations. LogiCAL runs at that threshold with the configuration's own cooldown,
   its cell named by its settings (`-2Lif0.025-nv-hor720-cd0`); each Snake healer runs once per
   period and candidate outlier threshold (`heal_thresholds`, tuning tag `cand:<threshold>`).
3. The grid. Runs that cannot differ are run once and shared (arm 0 ignores every pause
   setting). Each finished run is appended to `<out>/runs.jsonl` (`l332qt.run_store`), so an
   interrupted grid continues with `--resume`.
4. `runs.csv`: one row per (cell, arm, setting, tuning, chip) with the time-averaged logical
   error (`ler_mean`), the downtime (`pause_min`) and the error per in-service time
   (`ler_effective`). `scripts/make_campaign.py` reads these.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from l332qt import init_factor as IF
from l332qt import online as O
from l332qt import run_store as RS
from l332qt import stream as SM
from loguru import logger

SCAN_CONFIG = O.ROOT / "scan.yaml"
LOGICAL = "S-vor1-2L"
ALARM = "S-trig"  # the never-firing arm whose risks set LogiCAL's threshold
TOP_AXES = frozenset({"distances", "meas_min_per_qubit", "drift_profiles", "fault_rate_scale",
                      "hours", "k_abs"})
# settings the calibration runs take from online.yaml, not from the grid's axes
CALIBRATION_DEFAULTS = ("vor_z", "vor_horizon_min", "vor_noise_steps", "vor_ref_steps",
                        "cooldown_min")
LOGICAL_ONLY = (*SM.TWO_LEVEL_DEFAULTS, "select_seed", "accept_check")  # read by LogiCAL alone
# keys of the report runs that the calibration runs leave at their defaults
REPORT_ONLY = (*SM.SCHED_DEFAULTS, *SM.TWO_LEVEL_DEFAULTS, *SM.CONTROL_DEFAULTS)
# arm 0 never reacts: none of these change its run, so one run serves every configuration
ARM0_FREE = (
    "budget", "bucket_cap", "periods_min", "thresholds", "phase", "accept_seed", "cooldown_min",
    "cooldown_pass", "vor_horizon_min", "vor_pause_weight", "vor_z",
    "vor_noise_steps", "vor_noise_min", "vor_ref_steps", "vor_k_max",
    "reaction_overhead_min", "heal_threshold", *SM.SCHED_DEFAULTS,
)
RUNS_COLUMNS = (
    "cell", "init", "drift_profile", "faults", "fault_rate_scale", "rate_scale", "distance",
    "step_min", "meas_min_per_qubit", "budget", "reaction_overhead_min", "condition", "k",
    "variant", "setting", "chip", "cooldown_min", "tuning", "pause_min", "ler_mean",
    "in_service_frac", "ler_effective",
)


def merge(a: dict, b: dict | None) -> dict:
    """`a` with `b` merged in, nested dictionaries key by key."""
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_yaml(path: Path) -> dict:
    try:
        with path.open() as fh:
            return yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f"cannot read {path}: {err}") from err


def comma_list(text: str) -> list[str]:
    """A comma-separated option value as its non-empty parts, blanks dropped."""
    return [p for p in (s.strip() for s in text.split(",")) if p]


def chip_list(text: str) -> list[int]:
    """`--chips 10,11` as chip numbers, at least one."""
    parts = comma_list(text)
    try:
        chips = [int(p) for p in parts]
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            f"--chips wants integers like 10,11, got {text!r}") from err
    if not chips:
        raise argparse.ArgumentTypeError(f"--chips wants at least one chip, got {text!r}")
    return chips


def arm_list(text: str) -> list[str]:
    """`--conds 0,S-vor1-2L` as arm names, at least one."""
    arms = comma_list(text)
    if not arms:
        raise argparse.ArgumentTypeError(f"--conds wants at least one arm, got {text!r}")
    return arms


@dataclass
class Grid:
    """One grid of scan.yaml with its `extends` parent resolved."""

    name: str
    spec: dict
    calibration: dict

    @classmethod
    def load(cls, name: str, path: Path = SCAN_CONFIG) -> Grid:
        scan = load_yaml(path)
        return cls(name, cls._resolve(scan["grids"], name), scan["calibration"])

    @classmethod
    def _resolve(cls, grids: dict, name: str) -> dict:
        if name not in grids:
            raise ValueError(f"unknown grid {name!r}; known: {sorted(grids)}")
        g = copy.deepcopy(grids[name])
        if "extends" in g:
            parent = cls._resolve(grids, g.pop("extends"))
            g = {**parent, **g, "base": merge(parent.get("base", {}), g.get("base", {})),
                 "axes": {**parent.get("axes", {}), **g.get("axes", {})}}
        return g

    def heal_thresholds(self, arm: str) -> list[float]:
        """The candidate outlier thresholds of a Snake healer."""
        values = (self.spec.get("heal_thresholds") or {}).get(arm)
        if not values:
            raise ValueError(f"grid {self.name} has no heal_thresholds for {arm}")
        return [float(x) for x in values]

    def configs(self) -> list[dict]:
        """One run configuration per cell and axis combination named by a variant, with that
        variant's arms; the thresholds stay NaN until the calibration sets them."""
        root = merge(O.load_online_config(), {"schedule": "stream"})
        root["stream"] = {**SM.DEFAULTS, **(root.get("stream") or {})}
        root = merge(root, self.spec.get("base", {}))
        axes = self.spec.get("axes", {})
        out = []
        for cell, body in self.spec["cells"].items():
            for combo in itertools.product(*axes.values()):
                cfg = copy.deepcopy(root)
                for key, value in zip(axes, combo, strict=True):
                    if key in TOP_AXES:
                        cfg[key] = [value] if key == "distances" else value
                    else:
                        cfg["stream"][key] = value
                cfg = merge(cfg, body)
                hits = [v for v in self.spec["variants"]
                        if all(cfg["stream"].get(k) == x for k, x in v.items() if k != "arms")]
                if not hits:
                    continue
                IF.init_options(cfg["stream"])
                cfg["conditions"] = list(dict.fromkeys(a for v in hits for a in v["arms"]))
                cfg["stream"]["thresholds"] = [math.nan]
                cfg["drift_profile"] = cfg["drift_profiles"][0]
                cfg["cell"] = sota_cell(cfg, cell)
                out.append(cfg)
        return out


def sota_cell(cfg: dict, cell: str) -> str:
    """The cell name of a ReloQate- or CaliQEC-style configuration names its setting."""
    arms, st = cfg["conditions"], cfg["stream"]
    if len(arms) != 1 or "reloc_threshold" not in st:
        return cell
    if arms[0] == "R-reloc":
        return f"R-reloc-t{float(st['reloc_threshold']):g}"
    if arms[0] == "C-insitu":
        return f"C-insitu-p{float(st['insitu_period']):g}"
    return cell


def cell_name(cfg: dict) -> str:
    """A configuration's cell named by its settings. LogiCAL's: `-2L` then `i` (idle repairs),
    `b` (busy isolation), `f<bar>` (the whole-chip bar) and `g<min>` (`full_gap_min`), then `-ss<seed>` (random qubits),
    `-nv` (no verification) and `-cd<min>` (cooldown). Any configuration whose horizon is not the
    default adds `-hor<min>` (before LogiCAL's cooldown)."""
    st = {**SM.TWO_LEVEL_DEFAULTS, **cfg["stream"]}
    name, logical = cfg["cell"], cfg["conditions"] == [LOGICAL]
    if logical:
        tag = ("i" if st["level_idle"] else "") + ("b" if st["level_busy"] else "")
        if st["full_bar"] is not None:
            tag += f"f{float(st['full_bar']):g}"
        if st["full_gap_min"] is not None:
            tag += f"g{float(st['full_gap_min']):g}"
        name += f"-2L{tag}"
        if st.get("select_seed") is not None:
            name += f"-ss{int(st['select_seed'])}"
        if st.get("accept_check", "on") != "on":
            name += "-nv"
    horizon = float(st["vor_horizon_min"])
    if horizon != float(SM.DEFAULTS["vor_horizon_min"]):
        name += f"-hor{horizon:g}"
    return f"{name}-cd{float(st['cooldown_min']):g}" if logical else name


def signature(cfg: dict, job: tuple) -> str:
    """Everything that decides a run's rows; configurations with the same signature share it."""
    keep = {k: v for k, v in cfg.items() if k not in ("cell", "conditions", "tuning")}
    st = dict(keep["stream"])
    arm = job[3]
    if arm != LOGICAL:
        for k in LOGICAL_ONLY:
            st.pop(k, None)
    if arm == "0":
        keep.pop("meas_min_per_qubit", None)
        for k in ARM0_FREE:
            st.pop(k, None)
    keep["stream"] = st
    return json.dumps([keep, list(job)], sort_keys=True, default=str)


def filter_runs(cfgs: list[dict], *, chips: list[int] | None = None,
                conds: list[str] | None = None) -> list[dict]:
    """The configurations with only the chosen chips and arms, for a smaller run. An unknown chip
    or arm is an error. A configuration without any chosen chip or arm is dropped."""
    if chips is None and conds is None:
        return cfgs
    if chips is not None:
        known = sorted({c for cfg in cfgs for c in cfg["chips"]})
        unknown = [c for c in chips if c not in known]
        if unknown:
            raise ValueError(f"unknown chips {unknown}; the grid runs {known}")
    if conds is not None:
        known = list(dict.fromkeys(a for cfg in cfgs for a in cfg["conditions"]))
        unknown = [a for a in conds if a not in known]
        if unknown:
            raise ValueError(f"unknown arms {unknown}; the grid runs {known}")
    out = []
    for cfg in cfgs:
        keep_chips = [c for c in cfg["chips"] if chips is None or c in chips]
        keep_arms = [a for a in cfg["conditions"] if conds is None or a in conds]
        if keep_chips and keep_arms:
            out.append({**cfg, "chips": keep_chips, "conditions": keep_arms})
    return out


class Runner:
    """Runs (configuration, job) pairs in a process pool, each finished run saved at once."""

    def __init__(self, store: RS.RunStore, scales: dict, workers: int, init_dir: Path) -> None:
        self.store, self.scales, self.workers, self.init_dir = store, scales, workers, init_dir

    def run(self, work: list[tuple[dict, tuple]], phase: str) -> list[list[dict]]:
        keys = [RS.run_key(phase, signature(cfg, job)) for cfg, job in work]
        out: list = [self.store.get(k) for k in keys]
        todo = [i for i, rows in enumerate(out) if rows is None]
        logger.info("{}: {} runs, {} already saved", phase, len(work), len(work) - len(todo))
        if not todo:
            return out
        with ProcessPoolExecutor(max_workers=self.workers) as pool:
            futs = {pool.submit(SM.job_rows, {**work[i][0], "init_dir": str(self.init_dir)},
                                self.scales, work[i][1]): i for i in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                i = futs[fut]
                out[i] = self.store.put(phase, keys[i], fut.result())
                if n % 10 == 0 or n == len(todo):
                    logger.info("{}: {}/{} runs done", phase, n, len(todo))
        return out


class Calibration:
    """LogiCAL's alarm threshold per background from never-firing, fault-free S-trig runs."""

    def __init__(self, block: dict) -> None:
        self.chips = list(block["chips"])
        self.per_day = float(block["false_alarms_per_day"])

    @staticmethod
    def background(cfg: dict) -> tuple:
        return (cfg["drift_profile"], int(cfg["distances"][0]), int(cfg["stream"]["step_min"]),
                int(cfg["hours"]), tuple(cfg["rate_scales"]), str(cfg["stream"].get("init")))

    def jobs(self, cfgs: list[dict]) -> list[tuple[tuple, dict, tuple]]:
        base = O.load_online_config().get("stream") or {}
        out, seen = [], set()
        for cfg in cfgs:
            key = self.background(cfg)
            if key in seen:
                continue
            seen.add(key)
            c = copy.deepcopy(cfg)
            c.update(faults=None, chips=self.chips, conditions=[ALARM], cell="calibration")
            st = {k: v for k, v in c["stream"].items() if k not in REPORT_ONLY}
            for k in CALIBRATION_DEFAULTS:
                default = base.get(k, SM.DEFAULTS[k])
                if k in st and float(st[k]) != float(default):
                    st[k] = default
            c["stream"] = {**st, "thresholds": [math.inf], "budget": None, "reference": "off",
                           "vor_pause_weight": SM.DEFAULTS["vor_pause_weight"]}
            out += [(key, c, job) for job in SM.grid_jobs(c)]
        return out

    def threshold(self, risks: list[float], step_min: int) -> float:
        """The risk the calibration steps exceed `per_day` times a day."""
        r = np.asarray([x for x in risks if np.isfinite(x)], dtype=float)
        if r.size == 0:
            raise ValueError("no calibration risks")
        t = float(np.quantile(r, min(max(1.0 - self.per_day * step_min / 1440.0, 0.0), 1.0)))
        if np.count_nonzero(r == t) > 1:
            t = float(np.nextafter(t, np.inf))
        return t

    def thresholds(self, jobs: list[tuple[tuple, dict, tuple]],
                   results: list[list[dict]]) -> dict[tuple, float]:
        risks: dict[tuple, list[float]] = {}
        for (key, _, _), rows in zip(jobs, results, strict=True):
            risks.setdefault(key, []).extend(float(r["risk"]) for r in rows if r["epoch"] > 0)
        return {key: self.threshold(v, key[2]) for key, v in risks.items()}


def report_configs(cfgs: list[dict], grid: Grid) -> list[dict]:
    """Every configuration split by arm: LogiCAL at its threshold under its own cell name, each
    Snake healer once per period and candidate threshold, the other arms together."""
    out = []
    for cfg in cfgs:
        rest = [a for a in cfg["conditions"] if a != LOGICAL and a not in SM.THRESH_HEAL]
        if rest:
            c = {**copy.deepcopy(cfg), "conditions": rest}
            out.append({**c, "cell": cell_name(c)})
        if LOGICAL in cfg["conditions"]:
            c = copy.deepcopy(cfg)
            c.update(conditions=[LOGICAL], tuning="chosen")
            c["stream"]["cooldown_min"] = float(c["stream"]["cooldown_min"])
            c["cell"] = cell_name(c)
            out.append(c)
        healers = [a for a in cfg["conditions"] if a in SM.THRESH_HEAL]
        cell = cell_name({**cfg, "conditions": healers})
        for arm in healers:
            for period in cfg["stream"]["periods_min"]:
                for thr in grid.heal_thresholds(arm):
                    c = copy.deepcopy(cfg)
                    c.update(conditions=[arm], tuning=f"cand:{thr:g}", cell=cell)
                    c["stream"].update(periods_min=[float(period)], heal_threshold=thr)
                    out.append(c)
    return out


def relabel(rows: list[dict], cfg: dict) -> list[dict]:
    """A shared run's rows as the configuration `cfg` reports them."""
    budget = cfg["stream"].get("budget")
    return [{**r, "cell": cfg["cell"], "meas_min_per_qubit": float(cfg["meas_min_per_qubit"]),
             "budget": math.nan if budget is None else float(budget),
             "tuning": str(cfg.get("tuning", "")),
             "reaction_overhead_min": float(cfg["stream"].get("reaction_overhead_min", 0.0))}
            for r in rows]


def summary(rows: list[dict]) -> dict:
    """One run's row of runs.csv. The mean is over steps 1 to the end, weighted by the in-service
    share of each step (step 0 is the shared starting tune)."""
    rows = sorted(rows, key=lambda r: int(r["epoch"]))
    w = np.array([float(r["in_service"]) for r in rows[1:]])
    ler = np.array([float(r["ler"]) for r in rows[1:]])
    mean = float((w * ler).sum() / w.sum()) if w.sum() > 0 else math.nan
    frac = float(w.mean()) if w.size else math.nan
    out = {k: rows[0].get(k, "") for k in RUNS_COLUMNS[:18]}
    return {**out, "pause_min": float(rows[-1]["pause_min"]), "ler_mean": mean,
            "in_service_frac": frac, "ler_effective": mean / frac if frac > 0 else math.nan}


def write_csv(rows: Iterable[dict], path: Path, columns: tuple[str, ...]) -> None:
    try:
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    except OSError as err:
        raise RuntimeError(f"cannot write {path}: {err}") from err


class Scan:
    """One grid run end to end into `out`."""

    def __init__(self, grid: Grid, out: Path, *, workers: int, resume: bool = False,
                 chips: list[int] | None = None, conds: list[str] | None = None) -> None:
        self.grid, self.out = grid, out
        self.cfgs = filter_runs(grid.configs(), chips=chips, conds=conds)
        self.calibration = Calibration(grid.calibration)
        scales = O.resolve_scales(self.cfgs[0])
        store = RS.RunStore.open(
            out, config_hash=RS.digest({"grid": grid.spec, "cal": grid.calibration,
                                        "scales": scales}),
            label=f"grid {grid.name}", resume=resume)
        self.runner = Runner(store, scales, workers, out / "init")

    def run(self) -> Path:
        if any(a != "0" for cfg in self.cfgs for a in cfg["conditions"]):
            jobs = self.calibration.jobs(self.cfgs)
            thresholds = self.calibration.thresholds(
                jobs, self.runner.run([(c, j) for _, c, j in jobs], "calibration"))
            write_csv(({"background": k, "threshold": t} for k, t in thresholds.items()),
                      self.out / "calibration.csv", ("background", "threshold"))
            for cfg in self.cfgs:
                cfg["stream"]["thresholds"] = [thresholds[Calibration.background(cfg)]]
        else:
            logger.info("grid {}: only arm 0 selected, no calibration runs needed",
                        self.grid.name)
        cfgs = report_configs(self.cfgs, self.grid)
        unique: dict[str, tuple[dict, tuple]] = {}
        users: dict[str, list[dict]] = {}
        for cfg in cfgs:
            for job in SM.grid_jobs(cfg):
                sig = signature(cfg, job)
                unique.setdefault(sig, (cfg, job))
                users.setdefault(sig, []).append(cfg)
        results = self.runner.run(list(unique.values()), "grid")
        runs: dict[tuple, dict] = {}
        for sig, rows in zip(unique, results, strict=True):
            for cfg in users[sig]:
                row = summary(relabel(rows, cfg))
                runs.setdefault(tuple(str(row[c]) for c in RUNS_COLUMNS[:18]), row)
        path = self.out / "runs.csv"
        write_csv(sorted(runs.values(), key=lambda r: tuple(str(r[c]) for c in RUNS_COLUMNS[:18])),
                  path, RUNS_COLUMNS)
        logger.info("grid {}: {} runs written to {}", self.grid.name, len(runs), path)
        return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("grid", help="grid name in scan.yaml, e.g. joint2h-ibm")
    p.add_argument("--out", type=Path, help="output folder (default results/grids/<grid>)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chips", type=chip_list, metavar="10,11",
                   help="only these chips (default: every chip of the grid)")
    p.add_argument("--conds", type=arm_list, metavar="0,S-vor1-2L",
                   help="only these arms, by their code names (default: every arm)")
    p.add_argument("--scan-config", type=Path, default=SCAN_CONFIG)
    p.add_argument("--resume", action="store_true", help="continue a folder of this grid")
    a = p.parse_args(argv)
    O.setup_logging()
    out = a.out or O.ROOT / "results" / "grids" / a.grid
    try:
        Scan(Grid.load(a.grid, a.scan_config), out, workers=a.workers, resume=a.resume,
             chips=a.chips, conds=a.conds).run()
    except RS.RunStoreError as err:
        raise SystemExit(f"refused: {err}") from err


if __name__ == "__main__":
    main()
