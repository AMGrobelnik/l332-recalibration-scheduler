"""Write the booktabs bodies of Tables 2 and 3 from the campaign CSV files.

    uv run python scripts/make_tables.py [results/campaign] [--out results/tables]

Reads cells.csv and picks.csv from the campaign folder and writes table2.tex and
table3.tex into the --out folder. Each file holds one complete tabular
environment with booktabs rules; the paper only inputs it.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ENVIRONMENTS: tuple[tuple[str, str], ...] = (
    ("ibm", r"IBM faults"),
    ("ibm_x3", r"IBM faults $\times$3"),
    ("excursion_high", r"Excursions"),
    ("growth_fast_narrow", r"Fast drift"),
)
SHARED_APPROACH: dict[str, tuple[str, ...]] = {"ours_selective_only": ("ours",)}
NO_SETTING = "--"  # no setting met the goal on the tuning chips, or the run was not made
NCOLS = 1 + 2 * len(ENVIRONMENTS)
PAD = "4pt"
GROUP_GAP = "12pt"
TINT = r"\rowcolor{oursTint} "
LATENCY_LABEL = r"\shortstack{Latency\\(\% of time)}"
ERROR_LABEL = r"\shortstack{Logical\\error rate\\ ($\times10^{-3}$)}"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "tables"


@dataclass(frozen=True)
class Cell:
    """One campaign cell, averaged over its held-out chips."""

    name: str
    logical_error: float
    downtime: float


Key = tuple[str, str]  # (environment, approach)
PickKey = tuple[str, str, str]  # (environment, approach, role)
Slot = Cell | str  # a held-out cell, or NO_SETTING
Row = tuple[str, list[Slot], bool, bool, bool]  # label, cells, Err eligible, Down eligible, tinted


def read_cells(path: Path) -> dict[Key, list[Cell]]:
    """Map (environment, approach) to every cell of that approach."""
    cells: dict[Key, list[Cell]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["environment"], row["approach"])
            cell = Cell(
                name=row["cell"],
                logical_error=float(row["logical_error"]),
                downtime=float(row["downtime_min_day"]),
            )
            cells.setdefault(key, []).append(cell)
    return cells


def read_picks(path: Path) -> dict[PickKey, set[str]]:
    """Map (environment, approach, role) to the set of picked cell names; "" marks no setting."""
    picks: dict[PickKey, set[str]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["environment"], row["approach"], row["role"])
            picks.setdefault(key, set()).add(row["cell"])
    return picks


def slot(
    cells: dict[Key, list[Cell]],
    picks: dict[PickKey, set[str]],
    environment: str,
    approach: str,
    role: str,
) -> Slot:
    """The held-out cell picked for one environment, approach and role, or a dash."""
    names = {name for name in picks.get((environment, approach, role), set()) if name}
    if not names:
        return NO_SETTING
    if len(names) != 1:
        raise SystemExit(f"pick {(environment, approach, role)} names {len(names)} cells, expected one")
    (name,) = names
    # Selective-only cells run under the "ours" approach: same name, no threshold.
    home = [approach, *SHARED_APPROACH.get(approach, [])]
    matches = [cell for label in home for cell in cells.get((environment, label), []) if cell.name == name]
    if len(matches) != 1:
        raise SystemExit(f"pick {(environment, approach, role)} names cell {name!r}: {len(matches)} matches, expected one")
    return matches[0]


def random_slot(
    cells: dict[Key, list[Cell]],
    picks: dict[PickKey, set[str]],
    environment: str,
) -> Slot:
    """Mean over the seeds of the random-qubit control; a dash where no run was made.

    The pick names the seeds with "ss*", e.g. "ours-2Li-ss*-nv-cd240"; the mean is
    over every cell whose name matches it with "ss" followed by a seed number.
    """
    names = {name for name in picks.get((environment, "ours_random_qubits", "budget"), set()) if name}
    if not names:
        return NO_SETTING
    (name,) = names
    pattern = re.compile(re.escape(name).replace(re.escape("*"), r"\d+"))
    matches = [
        cell
        for cell in cells.get((environment, "ours_random_qubits"), [])
        if pattern.fullmatch(cell.name)
    ]
    if not matches:
        raise SystemExit(f"no ours_random_qubits seed cells for {environment} {name}")
    count = len(matches)
    return Cell(
        name=name,
        logical_error=sum(cell.logical_error for cell in matches) / count,
        downtime=sum(cell.downtime for cell in matches) / count,
    )


def format_error(value: float) -> str:
    """Logical error in units of 1e-3: 3 decimals below 5, 2 below 10, else 1."""
    scaled = value * 1000
    if scaled < 5:
        return f"{scaled:.3f}"
    if scaled < 10:
        return f"{scaled:.2f}"
    return f"{scaled:.1f}"


MINUTES_PER_DAY = 1440


def format_downtime(value: float) -> str:
    """Recalibration latency as the percent of time paused: minutes per day / 1440 x 100, 2 decimals."""
    return f"{value / MINUTES_PER_DAY * 100:.2f}"


def bold(text: str) -> str:
    return rf"\textbf{{{text}}}"


def cell_pair(
    cell: Slot,
    *,
    bold_err: bool = False,
    bold_down: bool = False,
) -> list[str]:
    """Return the Err and Lat strings of one environment column pair."""
    if isinstance(cell, str):
        return [cell, cell]
    err = format_error(cell.logical_error)
    down = format_downtime(cell.downtime)
    return [bold(err) if bold_err else err, bold(down) if bold_down else down]


def row_line(label: str, cells: Sequence[str], *, tint: bool = False) -> str:
    prefix = TINT if tint else ""
    return prefix + " & ".join([label, *cells]) + r" \\"


def column_spec() -> str:
    """Column template with the padding inside each column, so shaded rows reach the rules."""
    spec = [rf">{{\hspace{{{PAD}}}}}l<{{\hspace{{{PAD}}}}}"]
    last = len(ENVIRONMENTS) - 1
    for index in range(len(ENVIRONMENTS)):
        spec.append(rf">{{\hspace{{{PAD}}}}}r<{{\hspace{{{PAD}}}}}")
        gap = GROUP_GAP if index < last else PAD
        spec.append(rf">{{\hspace{{{PAD}}}}}r<{{\hspace{{{gap}}}}}")
    return "".join(spec)


def tabular(lines: Sequence[str]) -> str:
    """Wrap the rows in a complete tabular environment."""
    body = [
        r"\setlength{\tabcolsep}{0pt}",
        rf"\begin{{tabular}}{{{column_spec()}}}",
        *lines,
        r"\end{tabular}",
    ]
    return "\n".join(body) + "\n"


def header_lines() -> list[str]:
    spans = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{label}}}" for _, label in ENVIRONMENTS
    )
    rules = "".join(
        rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ENVIRONMENTS))
    )
    columns = " & ".join(["Metric", *([ERROR_LABEL, LATENCY_LABEL] * len(ENVIRONMENTS))])
    return [
        r"\toprule",
        f"Drift scenario & {spans} " + r"\\",
        r"\cmidrule(r){1-1}" + rules,
        columns + r" \\",
        r"\midrule",
    ]


def block_title(title: str) -> str:
    return rf"\multicolumn{{{NCOLS}}}{{l}}{{\textit{{{title}}}}} " + r"\\"


def best_in_env(rows: Sequence[Row], index: int, *, metric: str) -> set[int]:
    """The row holding the lowest eligible value in one environment; a tie goes to the bottom row."""
    values: dict[int, float] = {}
    for number, (_, cells, err_ok, down_ok, _) in enumerate(rows):
        cell = cells[index]
        if not isinstance(cell, Cell) or not (err_ok if metric == "err" else down_ok):
            continue
        values[number] = cell.logical_error if metric == "err" else cell.downtime
    if not values:
        return set()
    lowest = min(values.values())
    return {max(number for number, value in values.items() if value == lowest)}


def row_lines(
    rows: Sequence[Row],
    *,
    scope: Sequence[Row] | None = None,
) -> list[str]:
    """Rows with the best Err and best Lat bold per environment within scope.

    The scope defaults to the rows themselves; a table-wide comparison passes
    every row of the table as scope.
    """
    scope = rows if scope is None else scope
    position = {id(row): number for number, row in enumerate(scope)}
    best_err = [best_in_env(scope, i, metric="err") for i in range(len(ENVIRONMENTS))]
    best_down = [best_in_env(scope, i, metric="down") for i in range(len(ENVIRONMENTS))]
    lines: list[str] = []
    for row in rows:
        number = position[id(row)]
        label, cells, _, _, tinted = row
        pairs: list[str] = []
        for index, cell in enumerate(cells):
            pairs += cell_pair(
                cell,
                bold_err=number in best_err[index],
                bold_down=number in best_down[index],
            )
        lines.append(row_line(label, pairs, tint=tinted))
    return lines


def table2(
    cells: dict[Key, list[Cell]],
    picks: dict[PickKey, set[str]],
) -> str:
    def column(approach: str, role: str) -> list[Slot]:
        return [slot(cells, picks, env, approach, role) for env, _ in ENVIRONMENTS]

    top = [
        ("No maintenance", column("none", "reference")),
        ("Full recalibration once a day", column("timer", "reference")),
    ]
    lines = header_lines()
    lines.append(block_title("Baselines"))
    lines += [row_line(label, [p for c in cs for p in cell_pair(c)]) for label, cs in top]
    lines.append(r"\midrule")
    lines.append(block_title("Tuned for lowest errors"))
    lines += row_lines(
        [
            ("Snake healing, rise trigger", column("snake_rise", "lowest_errors"), True, False, False),
            ("Snake healing, threshold trigger", column("snake_threshold", "lowest_errors"), True, False, False),
            ("Ours", column("ours", "lowest_errors"), True, False, True),
        ]
    )
    lines.append(r"\midrule")
    lines.append(block_title("Tuned for lowest latency"))
    lines += row_lines(
        [
            ("Snake healing, rise trigger", column("snake_rise", "lowest_downtime"), False, True, False),
            ("Snake healing, threshold trigger", column("snake_threshold", "lowest_downtime"), False, True, False),
            ("Ours", column("ours", "lowest_downtime"), False, True, True),
        ]
    )
    lines.append(r"\midrule")
    lines.append(block_title("Budget-matched lowest errors"))
    lines += row_lines(
        [
            ("Snake healing, rise trigger", column("snake_rise", "budget"), True, False, False),
            ("Snake healing, threshold trigger", column("snake_threshold", "budget"), True, False, False),
            ("Ours", column("ours", "budget"), True, False, True),
        ]
    )
    lines.append(r"\midrule")
    lines.append(block_title("Ablations of Ours, budget-matched"))
    ablation_rows = [
        ("Selective recalibration of random qubits",
         [random_slot(cells, picks, env) for env, _ in ENVIRONMENTS], True, False, False),
        ("Without selective recalibration", column("ours_full_only", "budget"), True, False, False),
        ("Without full recalibration", column("ours_selective_only", "budget"), True, False, False),
    ]
    # Same as the budget-matched block: the lowest error of each environment is bold within
    # these rows; latency is not marked.
    lines += row_lines(ablation_rows)
    lines.append(r"\bottomrule")
    return tabular(lines)


def table3(
    cells: dict[Key, list[Cell]],
    picks: dict[PickKey, set[str]],
) -> str:
    def column(approach: str, role: str) -> list[Slot]:
        return [slot(cells, picks, env, approach, role) for env, _ in ENVIRONMENTS]

    ours_budget = column("ours", "budget")
    random_row: list[Slot] = [random_slot(cells, picks, env) for env, _ in ENVIRONMENTS]
    baseline_rows: list[Row] = [
        ("Snake healing, rise trigger", column("snake_rise", "budget"), True, False, False),
        ("Snake healing, threshold trigger", column("snake_threshold", "budget"), True, False, False),
    ]
    ablation_rows: list[Row] = [
        ("Selective recalibration of random qubits", random_row, True, False, False),
        ("Without selective recalibration", column("ours_full_only", "budget"), True, False, False),
        ("Without full recalibration", column("ours_selective_only", "budget"), True, False, False),
    ]
    final_row: list[Row] = [("Ours", ours_budget, True, False, True)]
    # One scope for the whole table: the bold is a table-wide comparison.
    scope = [*baseline_rows, *ablation_rows, *final_row]
    lines = header_lines()
    lines.append(block_title("Baselines"))
    lines += row_lines(baseline_rows, scope=scope)
    lines.append(r"\midrule")
    lines.append(block_title("Ablations"))
    lines += row_lines(ablation_rows, scope=scope)
    lines.append(r"\midrule")
    lines += row_lines(final_row, scope=scope)
    lines.append(r"\bottomrule")
    return tabular(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path, nargs="?", default=DEFAULT_OUT.parent / "campaign",
                        help="campaign folder with cells.csv and picks.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the .tex files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells = read_cells(args.campaign / "cells.csv")
    picks = read_picks(args.campaign / "picks.csv")
    (args.out / "table2.tex").write_text(table2(cells, picks))
    (args.out / "table3.tex").write_text(table3(cells, picks))
    print(f"wrote {args.out / 'table2.tex'} and {args.out / 'table3.tex'}")


if __name__ == "__main__":
    main()
