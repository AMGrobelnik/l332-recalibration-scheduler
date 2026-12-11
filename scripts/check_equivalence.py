"""Seeded equivalence check against the code that produced the report's numbers.

Runs a few report cells (one held-out chip each) twice: once in this repository and once in the
generating code, checked out from its git repository at the tag that ran the campaign, and
asserts that the per-step logical error rates and the downtime agree exactly.

    uv run python scripts/check_equivalence.py --reference-repo <generating-code-repo>
    uv run python scripts/check_equivalence.py --reference-repo <repo> --hours 24 none-ibm

The reference results are cached under results/equivalence/<tag>/, so only this repository's
side is rerun after a change.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "equivalence"
CHIP = 10
INIT = "plain_ms"
SCALES = {"sq": 0.974163093353333, "cz": 1.617828956317653, "idle": 1.286856933901095}
TREE_FILES = ("src", "config.yaml", "drift.yaml", "faults.yaml", "online.yaml", "scan.yaml")
SNAKE = {"full_bar": None, "cooldown_min": 60, "vor_horizon_min": 240, "level_busy": True,
         "accept_check": "on", "periods_min": [720]}


@dataclass(frozen=True)
class Cell:
    """One report cell on one chip: the grid it comes from, its arm, the grid settings that pick
    it out (`select`) and the settings the campaign's tuning stage fixed for it (`fixed`)."""

    name: str
    grid: str
    arm: str
    tag: str = "r57"
    select: dict[str, Any] = field(default_factory=dict)
    fixed: dict[str, Any] = field(default_factory=dict)


def _logical(name: str, env: str, horizon: int, threshold: float) -> Cell:
    return Cell(
        f"logical-{name}", f"joint2h-{env}", "S-vor1-2L",
        select={"level_idle": True, "level_busy": False, "accept_check": "off", "full_bar": 0.025,
                "vor_horizon_min": horizon, "cooldown_min": 0, "periods_min": [720]},
        fixed={"thresholds": [threshold]},
    )


CELLS = (
    Cell("none-ibm", "joint2h-ibm", "0"),
    Cell("none-fast", "joint2h-growth-fast-narrow", "0"),
    _logical("ibm", "ibm", 720, 0.2511967910121623),
    _logical("fast", "growth-fast-narrow", 30, 80.25591706669267),
    Cell("random-ibm", "randb-ibm", "S-vor1-2L", select={"select_seed": 0},
         fixed={"thresholds": [0.2511967910121623]}),
    Cell("full-ibm", "joint2h-ibm", "F",
         select={**SNAKE, "periods_min": [240]}),
    Cell("snake-thr-ibm", "joint2h-ibm", "H-thr",
         select={**SNAKE, "periods_min": [120]}, fixed={"heal_threshold": 1.5}),
    # Snake's rise trigger at a 120-min period (the report's is 720) so a short run reacts
    Cell("snake-rise-ibm", "joint2h-ibm", "H-rise-thr", select=SNAKE,
         fixed={"heal_threshold": 0.075, "periods_min": [120]}),
    Cell("snake-rise-fast", "joint2h-growth-fast-narrow", "H-rise-thr",
         select=SNAKE, fixed={"heal_threshold": 0.00625, "periods_min": [120]}),
    Cell("reloqate-ibm", "sotaf3-ibm", "R-reloc", tag="r58",
         select={"reloc_threshold": 0.99}),
    Cell("caliqec-ibm", "sotaf3-ibm", "C-insitu", tag="r58",
         select={"insitu_period": 60}),
)


def _run(cell: Cell, cfgs: list[dict], hours: float | None) -> dict[str, Any]:
    """Runs the first configuration of `cfgs` that has the cell's arm and settings."""
    from l332qt import stream as SM

    for cfg in cfgs:
        st = cfg["stream"]
        if (cell.arm in cfg["conditions"] and str(st.get("init")) == INIT
                and all(st.get(k) == v for k, v in cell.select.items())):
            break
    else:
        raise ValueError(f"no configuration of {cell.grid} matches {cell.name}")
    cfg = {**cfg, "conditions": [cell.arm], "scales": SCALES,
           "stream": {**cfg["stream"], **cell.fixed}}
    if hours is not None:
        cfg["hours"] = hours
    job = next(j for j in SM.grid_jobs(cfg) if j[0] == CHIP and str(j[3]) == cell.arm and not j[7])
    rows = SM.job_rows(cfg, SCALES, job)
    return {"ler": [r["ler"] for r in rows], "pause_min": rows[-1]["pause_min"]}


def legacy_run(cell: Cell, hours: float | None) -> dict[str, Any]:
    """Runs `cell` with the generating code's API (`trig_scan` grids, `stream` jobs)."""
    from l332qt import trig_scan as T

    scan = T.load_scan()
    grid = T.grid_spec(scan, f"two-level-stack-{cell.grid}-d7")
    cal = T.grid_cal(scan, grid)
    return _run(cell, T.cell_configs(grid, cal_multipliers=list(cal["multipliers"])), hours)


def export_tree(repo: Path, tag: str) -> Path:
    """The generating code at `tag`, unpacked once under results/equivalence/<tag>/."""
    tree = OUT / tag
    if (tree / "src").is_dir():
        return tree
    tree.mkdir(parents=True, exist_ok=True)
    archive = tree / "tree.tar"
    try:
        with archive.open("wb") as fh:
            subprocess.run(["git", "-C", str(repo), "archive", tag, *TREE_FILES],
                           stdout=fh, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(tree, filter="data")
    except (OSError, subprocess.CalledProcessError, tarfile.TarError) as err:
        raise RuntimeError(f"cannot export {tag} from {repo}: {err}") from err
    archive.unlink()
    return tree


def reference_run(cell: Cell, repo: Path, hours: float | None) -> dict[str, Any]:
    """The generating code's result for `cell`, from the cache or a fresh subprocess run."""
    tree = export_tree(repo, cell.tag)
    cache = tree / f"{cell.name}-h{hours or 'grid'}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cmd = [sys.executable, str(Path(__file__).resolve()), "--legacy", cell.name]
    if hours is not None:
        cmd += ["--hours", str(hours)]
    env = {**os.environ, "PYTHONPATH": str(tree / "src")}
    try:
        out = subprocess.run(cmd, cwd=tree, env=env, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as err:
        raise RuntimeError(f"reference run of {cell.name} failed:\n{err.stderr[-2000:]}") from err
    result = json.loads(out.stdout.strip().splitlines()[-1])
    cache.write_text(json.dumps(result))
    return result


def copy_run(cell: Cell, hours: float | None) -> dict[str, Any]:
    """This repository's result for `cell` (`l332qt.scan` grids)."""
    from l332qt import scan as S

    return _run(cell, S.Grid.load(cell.grid).configs(), hours)


def compare(cell: Cell, repo: Path, hours: float | None) -> tuple[str, bool]:
    ref, new = reference_run(cell, repo, hours), copy_run(cell, hours)
    same = ref == new
    mean = sum(new["ler"]) / len(new["ler"])
    line = (f"{cell.name:16s} {'EQUAL' if same else 'DIFFERENT':9s} steps={len(new['ler'])} "
            f"ler_mean={mean!r} pause_min={new['pause_min']!r}")
    if not same:
        ref_mean = sum(ref["ler"]) / len(ref["ler"])
        line += f" reference ler_mean={ref_mean!r} pause_min={ref['pause_min']!r}"
    return line, same


def main(argv: list[str] | None = None) -> int:
    names = [c.name for c in CELLS]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cells", nargs="*", default=names, metavar="CELL",
                        help=f"cells to check, any of {', '.join(names)} (default: all)")
    parser.add_argument("--reference-repo", type=Path, required=True,
                        help="git repository of the generating code")
    parser.add_argument("--hours", type=float, default=6.0,
                        help="run length in hours (default 6; 24 is the report's full day)")
    parser.add_argument("--workers", type=int, default=len(names))
    parser.add_argument("--legacy", metavar="CELL", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    by_name = {c.name: c for c in CELLS}
    unknown = set(args.cells) - set(by_name)
    if unknown:
        parser.error(f"unknown cells {sorted(unknown)}")
    if args.legacy:
        print(json.dumps(legacy_run(by_name[args.legacy], args.hours)))
        return 0
    cells = [by_name[n] for n in args.cells]
    for tag in {c.tag for c in cells}:
        export_tree(args.reference_repo, tag)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(compare, cells, [args.reference_repo] * len(cells),
                                [args.hours] * len(cells)))
    for line, _ in results:
        print(line, flush=True)
    ok = all(same for _, same in results)
    print("ALL EQUAL" if ok else "MISMATCH")
    (OUT / "last.json").write_text(json.dumps(
        {"cells": [asdict(c) for c in cells], "hours": args.hours, "equal": ok}, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
