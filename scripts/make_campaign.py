"""Build the campaign tables behind Tables 2-3 and Fig. 2 from the grids' run summaries.

    uv run python scripts/make_campaign.py [--grids results/grids] [--out results/campaign]

Each grid folder (written by `l332qt.scan`) holds runs.csv, one row per (cell, arm, setting,
chip). Settings are chosen on the tuning grids (chips 900-909) and reported on the held-out
grids (chips 10-29). Writes three files into --out:

- cells.csv: one row per complete held-out cell (20 chips) with its mean and standard error.
- chips.csv: the per-chip values of those cells.
- picks.csv: per environment, approach and goal, the held-out cell the tuning rule picks.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = {"ibm": "ibm", "ibm_x3": "ibm3x", "excursion_high": "excursion-high",
                "growth_fast_narrow": "growth-fast-narrow"}
HELD_OUT_CHIPS = frozenset(range(10, 30))
TUNING_CHIPS = frozenset(range(900, 910))
HELD_OUT_FAMILIES = ("joint2h", "fullonlyh", "sotaf3", "randb", "extrah", "extrah2-ours")
# Extra tuning grids, pooled with the joint2 grid of their environment (same chips and seeds). A
# pick made on the pool that the joint2h grid lacks is reported from an extra held-out family.
EXTRA_TUNING = {"growth_fast_narrow": ("extra-ours", "extra-snake", "extra2h60-ours",
                                       "extra2h120-ours")}
EXTRA_HELD_OUT = ("extrah", "extrah2-ours")
KEY_COLUMNS = ("condition", "cell", "budget", "setting", "tuning", "init")
ONCE_A_DAY = 720.0  # the timer period whose tuning error caps the lowest-downtime goal
EXCLUDED_TIMER_PERIODS = frozenset({1440.0})
BUDGET_MIN_PER_DAY = 102.4  # downtime of one full recalibration a day
GOALS = ("lowest_errors", "lowest_downtime", "best_combined", "budget")
TUNED = ("timer", "snake_threshold", "snake_rise", "ours", "ours_selective_only")
WITH_BUDGET = ("ours", "ours_selective_only", "snake_threshold", "snake_rise")
INSITU = {"R-reloc": "reloqate_style", "C-insitu": "caliqec_style"}
ARM_APPROACH = {"0": "none", "F": "timer", "H-thr": "snake_threshold", "H-rise-thr": "snake_rise"}
SEED = re.compile(r"-ss\d+")
# ours with a whole-chip threshold (and optionally `full_gap_min`, tag g<min>)
FULL_BAR = re.compile(r"-2Lif[0-9.]+(?:g\d+)?-nv(?:-hor\d+)?-cd\d+$")
PICK_HEADER = ["environment", "approach", "role", "cell", "tuning_grid", "tuning_cell",
               "held_out_grid", "status"]

type Key = tuple[str, ...]


@dataclass(frozen=True)
class Result:
    """Logical error, downtime (min/day) and effective logical error of one run or a mean."""

    ler: float
    pause: float
    eff: float

    @staticmethod
    def mean(rows: list[Result]) -> Result:
        n = len(rows)
        return Result(sum(r.ler for r in rows) / n, sum(r.pause for r in rows) / n,
                      sum(r.eff for r in rows) / n)


def label(key: Key) -> str:
    """The cell's name in the report: ours-..., none (init), or `<arm> p<setting>[ nocap][ t<thr>]`."""
    cond, cell, budget, setting, tuning, init = key
    if cond.startswith("S-"):
        return cell.replace("arrivals", "ours")
    if cond == "0":
        return f"none ({init})"
    thr = tuning.replace("cand:", " t") if tuning not in ("", "chosen") else ""
    cap = "" if budget in ("1.0", "") else (" nocap" if budget == "nan" else f" B{budget}")
    return f"{cond} p{float(setting):g}{cap}{thr}"


def approach(key: Key, family: str) -> str:
    """The approach a run belongs to, as named in the report's tables."""
    cond, cell = key[0], key[1]
    if cond in INSITU:
        return INSITU[cond]
    if cond in ARM_APPROACH:
        return ARM_APPROACH[cond]
    if not cond.startswith("S-"):
        raise ValueError(f"unknown arm {cond!r} in cell {cell!r}")
    if SEED.search(cell):
        return "ours_random_qubits"
    if family.startswith("fullonly"):
        return "ours_full_only"
    return "ours"


@dataclass(frozen=True)
class Cell:
    """One held-out cell: its per-chip results and their mean."""

    environment: str
    family: str
    grid: str
    approach: str
    label: str
    chips: dict[int, Result]

    @property
    def mean(self) -> Result:
        return Result.mean(list(self.chips.values()))

    @property
    def err_se(self) -> float:
        v = [r.ler for r in self.chips.values()]
        m = sum(v) / len(v)
        return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


@dataclass(frozen=True)
class Held:
    """The held-out cell a pick resolves to, or why there is none."""

    cell: Cell | None
    status: str


class GridRuns:
    """The runs.csv of one grid, grouped by run key and chip."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.runs: dict[Key, dict[int, Result]] = defaultdict(dict)
        path = folder / "runs.csv"
        if not path.is_file():
            return
        with path.open(newline="") as fh:
            for rec in csv.DictReader(fh):
                key = tuple(rec[c] for c in KEY_COLUMNS)
                chip = int(rec["chip"])
                if chip in self.runs[key]:
                    raise ValueError(f"duplicate chip {chip} for {key} in {path}")
                self.runs[key][chip] = Result(float(rec["ler_mean"]), float(rec["pause_min"]),
                                              float(rec["ler_effective"]))

    def __bool__(self) -> bool:
        return bool(self.runs)

    def complete(self, chips: frozenset[int]) -> dict[Key, dict[int, Result]]:
        """The keys run on every one of `chips` (and on no other chip)."""
        out = {}
        for key, by_chip in self.runs.items():
            if not set(by_chip) <= chips:
                raise ValueError(f"{self.folder}: chips outside {min(chips)}-{max(chips)}")
            if len(by_chip) == len(chips):
                out[key] = by_chip
        return out


class Tuning:
    """Mean results of one tuning grid and the pick rule applied to them."""

    def __init__(self, runs: GridRuns, family: str, extra: tuple[GridRuns, ...] = ()) -> None:
        self.grid = runs.folder.name
        self.family = family
        self.stats = {k: Result.mean(list(c.values())) for k, c in runs.complete(TUNING_CHIPS).items()}
        # The extra grids widen only the budget-matched goal's pool, at the low-latency end.
        self.budget_stats = dict(self.stats)
        for more in extra:  # the same key in two grids is the same run
            self.budget_stats.update({k: Result.mean(list(c.values()))
                                      for k, c in more.complete(TUNING_CHIPS).items()})

    def period_ler(self, period: float) -> float | None:
        refs = [k for k in self.stats if k[0] == "F" and float(k[3]) == period]
        return self.stats[refs[0]].ler if refs else None

    def pool(self, name: str, *, budget: bool = False) -> dict[Key, Result]:
        """The tuning results of one approach; ours splits into the cells with a whole-chip
        threshold (`ours`) and those without (`ours_selective_only`). `budget`: with the extra
        grids."""
        stats = self.budget_stats if budget else self.stats
        if name in ("ours", "ours_selective_only"):
            full = name == "ours"
            return {k: s for k, s in stats.items() if approach(k, self.family) == "ours"
                    and bool(FULL_BAR.search(label(k))) == full}
        return {k: s for k, s in stats.items()
                if approach(k, self.family) == name
                and not (k[0] == "F" and float(k[3]) in EXCLUDED_TIMER_PERIODS)}

    def picks(self, pool: dict[Key, Result], ceiling: float | None) -> dict[str, Key | None]:
        """Lowest error; lowest downtime with error at most the ceiling; lowest effective error;
        lowest error within the once-a-day downtime budget."""
        if not pool:
            return dict.fromkeys(GOALS)
        under = [k for k in pool if ceiling is not None and pool[k].ler <= ceiling]
        within = [k for k in pool if pool[k].pause <= BUDGET_MIN_PER_DAY]
        return {
            "lowest_errors": min(pool, key=lambda k: pool[k].ler),
            "lowest_downtime": min(under, key=lambda k: pool[k].pause) if under else None,
            "best_combined": min(pool, key=lambda k: pool[k].eff),
            "budget": min(within, key=lambda k: (pool[k].ler, pool[k].pause)) if within else None,
        }


class Campaign:
    """Held-out cells of every environment and the picks that select among them."""

    def __init__(self, grids: Path) -> None:
        self.grids = grids
        self.cells: list[Cell] = []
        self.held: dict[tuple[str, str, str], Cell] = {}
        for env, suffix in ENVIRONMENTS.items():
            for family in HELD_OUT_FAMILIES:
                runs = GridRuns(grids / f"{family}-{suffix}")
                for key, chips in runs.complete(HELD_OUT_CHIPS).items():
                    cell = Cell(env, family, runs.folder.name, approach(key, family), label(key),
                                dict(chips))
                    if cell.approach == "none" and family != "joint2h":
                        continue  # one no-maintenance reference per environment
                    self.held.setdefault((family, env, cell.label), cell)
                    self.cells.append(cell)

    def tuning(self, family: str, env: str) -> Tuning | None:
        runs = GridRuns(self.grids / f"{family}-{ENVIRONMENTS[env]}")
        extra = tuple(GridRuns(self.grids / f"{e}-{ENVIRONMENTS[env]}")
                      for e in EXTRA_TUNING.get(env, ())) if family == "joint2" else ()
        return Tuning(runs, family, extra) if runs else None

    def lookup(self, family: str, env: str, name: str | None) -> Held:
        if name is None:
            return Held(None, "no_tuned_pick")
        cell = self.held.get((family, env, name))
        if cell is None and family == "joint2h":
            cell = next((c for f in EXTRA_HELD_OUT if (c := self.held.get((f, env, name)))), None)
        return Held(cell, "ok" if cell else "missing_held_out")

    def random_qubits(self, env: str, name: str | None) -> Held:
        """Mean over the random-qubit seeds of the ours budget pick (`-ss<seed>` cells)."""
        if name is None:
            return Held(None, "no_tuned_pick")
        head, tail = "-".join(name.split("-")[:2]), "-".join(name.split("-")[2:])
        pattern = re.compile(rf"{re.escape(head)}-ss\d+-{re.escape(tail)}")
        seeds = [c for (f, e, lab), c in self.held.items()
                 if f == "randb" and e == env and pattern.fullmatch(lab)]
        if not seeds:
            return Held(None, "missing_held_out")
        chips = {c: Result.mean([s.chips[c] for s in seeds]) for c in seeds[0].chips}
        cell = Cell(env, "randb", seeds[0].grid, "ours_random_qubits", f"{head}-ss*-{tail}", chips)
        self.cells.append(cell)
        return Held(cell, "ok")

    def picks(self, env: str) -> list[list[object]]:
        """One row per (approach, goal): the tuning grid and cell it was picked on and the
        held-out cell that reports it."""
        suffix = ENVIRONMENTS[env]
        rows: list[list[object]] = []

        def add(name: str, role: str, held: Held, tuning: str, cell: str) -> None:
            rows.append([env, name, role, held.cell.label if held.cell else "", tuning, cell,
                         held.cell.grid if held.cell else "", held.status])

        for name, ref in (("timer", "F p720"), ("none", "none (plain_ms)")):
            add(name, "reference", self.lookup("joint2h", env, ref), "", ref)
        tuning = self.tuning("joint2", env)
        if tuning is None:
            raise ValueError(f"no tuning grid joint2-{suffix} under {self.grids}")
        ceiling = tuning.period_ler(ONCE_A_DAY)
        chosen = {n: tuning.picks(tuning.pool(n), ceiling) for n in TUNED}
        for n in WITH_BUDGET:
            chosen[n]["budget"] = tuning.picks(tuning.pool(n, budget=True), ceiling)["budget"]
        for name in TUNED:
            for role in GOALS if name in WITH_BUDGET else GOALS[:3]:
                name_of = label(k) if (k := chosen[name][role]) else None
                add(name, role, self.lookup("joint2h", env, name_of), tuning.grid, name_of or "")
        insitu = self.tuning("sotat2", env)
        for name in INSITU.values():
            pool = insitu.pool(name) if insitu else {}
            name_of = label(min(pool, key=lambda k: pool[k].ler)) if pool else None
            add(name, "lowest_errors", self.lookup("sotaf3", env, name_of), f"sotat2-{suffix}",
                name_of or "")
        name_of = label(k) if (k := chosen["ours"]["budget"]) else None
        add("ours_random_qubits", "budget", self.random_qubits(env, name_of), tuning.grid,
            name_of or "")
        full = self.tuning("fullonly", env)
        for role in GOALS:
            k = full.picks(full.pool("ours_full_only"), ceiling)[role] if full else None
            name_of = label(k) if k else None
            add("ours_full_only", role, self.lookup("fullonlyh", env, name_of), f"fullonly-{suffix}",
                name_of or "")
        return rows

    def write(self, out: Path) -> None:
        picks = [row for env in ENVIRONMENTS for row in self.picks(env)]
        order = {f: i for i, f in enumerate(HELD_OUT_FAMILIES)}
        seen, cells = set(), []
        for cell in sorted(self.cells, key=lambda c: order[c.family]):
            if (ident := (cell.environment, cell.approach, cell.label)) not in seen:
                seen.add(ident)
                cells.append(cell)
        write_csv(out / "picks.csv", PICK_HEADER, picks)
        write_csv(out / "cells.csv", ["environment", "approach", "cell", "n_chips",
                                      "logical_error", "downtime_min_day", "err_se"],
                  [[c.environment, c.approach, c.label, len(c.chips), c.mean.ler, c.mean.pause,
                    c.err_se] for c in cells])
        write_csv(out / "chips.csv", ["environment", "approach", "cell", "chip", "logical_error",
                                      "downtime_min_day"],
                  [[c.environment, c.approach, c.label, chip, r.ler, r.pause]
                   for c in cells for chip, r in sorted(c.chips.items())])
        print(f"wrote {out}: {len(cells)} cells, {len(picks)} picks")


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grids", type=Path, default=ROOT / "results" / "grids")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "campaign")
    args = parser.parse_args(argv)
    Campaign(args.grids).write(args.out)


if __name__ == "__main__":
    main()
