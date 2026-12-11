"""Fig. 2: logical error relative to no maintenance against recalibration latency.

    uv run python scripts/make_fig2.py [--campaign results/campaign] [--out results/figures]

Reads the held-out picks (picks.csv) and per-chip values (chips.csv) written by
make_campaign.py. Points are the picked held-out settings of each approach, as in Tables 2 and 3.
Bars are paired 95% percentile bootstrap intervals over chips (N_BOOT resamples, seed SEED):
vertical for the ratio, horizontal for mean latency, shown as percent of time (minutes per day /
1440 x 100). The dashed line is the 102.4 min/day budget. Writes fig2-tradeoff.png and .pdf.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 10000
MINUTES_PER_DAY = 1440
BUDGET_MIN_DAY = 102.4  # full recalibration once a day, the cap of the budget-matched rows
SEED = 20261210
BLUE = "#0072B2"
AMBER = "#E69F00"
GREY = "#8C8C8C"
# (environment, title, x-axis maximum in min/day, y scale)
PANELS = [
    ("ibm", "IBM faults", 240.0, "linear"),
    ("ibm_x3", "IBM faults ×3", 240.0, "linear"),
    ("excursion_high", "Excursions", 240.0, "linear"),
    ("growth_fast_narrow", "Fast drift", 600.0, "log"),
]
# approach groups (chips.csv names) and the picks.csv roles that are drawn
APPROACHES = {
    "Ours": dict(marker="D", color=BLUE, mec="white", mew=0.4, ms=6, zorder=4,
                 groups=("ours",), roles=("lowest_errors", "lowest_downtime", "budget")),
    "Snake healing": dict(marker="^", color=AMBER, mew=0, ms=6, zorder=6,
                          groups=("snake_rise", "snake_threshold"),
                          roles=("lowest_errors", "lowest_downtime", "budget")),
    "Baselines": dict(marker="s", color=GREY, mew=0, ms=5, zorder=3,
                      groups=("none", "timer"), roles=("reference",)),
}
Key = tuple[str, str, str]  # (environment, approach, cell)


def read_chips(path: Path) -> dict[Key, dict[str, tuple[float, float]]]:
    """Map (environment, approach, cell) to {chip: (logical_error, downtime)}."""
    chips: dict[Key, dict[str, tuple[float, float]]] = defaultdict(dict)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["environment"], row["approach"], row["cell"])
            chips[key][row["chip"]] = (float(row["logical_error"]), float(row["downtime_min_day"]))
    return chips


def read_picks(path: Path) -> list[tuple[str, str, str, str]]:
    """(environment, approach, role, cell) for every pick that names a cell."""
    with path.open(newline="") as handle:
        return [
            (row["environment"], row["approach"], row["role"], row["cell"])
            for row in csv.DictReader(handle)
            if row["cell"]
        ]


def interval(draws: np.ndarray) -> tuple[float, float]:
    """95% percentile interval with the quantile rule of the uncertainty script (no interpolation)."""
    s = np.sort(draws)
    return float(s[int(0.025 * len(s))]), float(s[min(len(s) - 1, int(0.975 * len(s)))])


def records(env: str, chips: dict[Key, dict], picks: list) -> list[dict]:
    """One record per drawn point of one panel, with bootstrap draws over the chips both need."""
    none_key = (env, "none", "none (plain_ms)")
    drawn: list[tuple[str, str, Key]] = []  # (approach name, role, key)
    for name, spec in APPROACHES.items():
        for pick_env, approach, role, cell in picks:
            if pick_env == env and approach in spec["groups"] and role in spec["roles"]:
                drawn.append((name, role, (env, approach, cell)))
    keys = [key for _, _, key in drawn] + [none_key]
    common = sorted(set.intersection(*(set(chips[k]) for k in keys)))
    n = len(common)
    rng = random.Random(SEED)
    idx = np.array([[rng.randrange(n) for _ in range(n)] for _ in range(N_BOOT)])
    err = {k: np.array([chips[k][c][0] for c in common]) for k in keys}
    down = {k: np.array([chips[k][c][1] for c in common]) for k in keys}
    none_boot = err[none_key][idx].mean(axis=1)
    none_mean = err[none_key].mean()
    recs: list[dict] = []
    seen: set[tuple] = set()
    for name, role, key in drawn:
        ratio_boot = err[key][idx].mean(axis=1) / none_boot
        lo, hi = interval(ratio_boot)
        xlo, xhi = interval(down[key][idx].mean(axis=1))
        x = float(down[key].mean())
        y = float(err[key].mean() / none_mean)
        if (name, round(x, 9), round(y, 9)) in seen:
            continue  # identical cells are drawn once
        seen.add((name, round(x, 9), round(y, 9)))
        recs.append(dict(name=name, role=role, cell=key[2], x=x, y=y, lo=lo, hi=hi, xlo=xlo, xhi=xhi))
    return recs


def linear_axis(lo: float, hi: float) -> tuple[float, float, list[float]]:
    """Limits just outside the points [lo, hi] and the round ticks inside, 4 to 5 of them."""
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    best = None
    for s in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2):
        ticks = [round(k * s, 6) for k in range(math.ceil(lo / s), math.floor(hi / s) + 1)]
        if len(ticks) <= 5 and (best is None or len(ticks) > len(best)):
            best = ticks
        if 4 <= len(ticks) <= 5:
            break
    return lo, hi, best


def marker_kwargs(spec: dict) -> dict:
    return {k: v for k, v in spec.items() if k not in ("groups", "roles")}


def pct(minutes: float) -> float:
    """Minutes per day as the percent of time paused."""
    return minutes / MINUTES_PER_DAY * 100


def draw(ax, drawn: list[tuple[dict, dict]], xmax_min: float) -> None:
    """Draw one panel; xmax_min is the axis maximum in minutes per day, the axis itself is in percent."""
    xmax = pct(xmax_min)
    edge = xmax
    # off-scale labels: the higher point is labelled above its arrow, the lower one below
    off = sorted((r for r, _ in drawn if pct(r["x"]) > edge), key=lambda r: r["y"])
    for r, spec in drawn:
        x, xlo, xhi = pct(r["x"]), pct(r["xlo"]), pct(r["xhi"])
        xp = min(x, edge)
        if r["hi"] > r["lo"]:
            xerr = None if x > edge else [[x - xlo], [xhi - x]]
            ax.errorbar(xp, r["y"], yerr=[[r["y"] - r["lo"]], [r["hi"] - r["y"]]], xerr=xerr,
                        fmt="none", ecolor=spec["color"], elinewidth=0.6, capsize=0, zorder=2)
        ax.plot(xp, r["y"], ls="", clip_on=False, **marker_kwargs(spec))
        if x > edge:
            # off-scale point: marker at the edge, short arrow after it, value above the arrow
            ax.annotate("", xy=(xmax + pct(20), r["y"]), xytext=(xmax + pct(6), r["y"]),
                        arrowprops=dict(arrowstyle="-|>", lw=0.5, color=spec["color"], shrinkA=0, shrinkB=0),
                        annotation_clip=False, zorder=3)
            above = len(off) < 2 or r is off[-1]
            ax.annotate(f"{x:.1f}", xy=(xmax + pct(6), r["y"]), xytext=(0, 3 if above else -3),
                        textcoords="offset points", ha="left", va="bottom" if above else "top",
                        fontsize=7, annotation_clip=False)
    ax.axvline(pct(BUDGET_MIN_DAY), color="black", lw=0.6, ls="--", zorder=1)
    ax.set_xlim(-0.05 * xmax, xmax)
    ax.set_xticks([0, 5, 10, 15] if xmax_min <= 240 else [0, 10, 20, 30, 40])
    ax.minorticks_off()
    ax.set_xlabel("Recalibration latency\n(% of time)", labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, default=ROOT / "results" / "campaign")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    chips = read_chips(args.campaign / "chips.csv")
    picks = read_picks(args.campaign / "picks.csv")
    panels = []
    for env, title, xmax, yscale in PANELS:
        recs = records(env, chips, picks)
        drawn: list[tuple[dict, dict]] = []
        for name, spec in APPROACHES.items():
            for r in recs:
                if r["name"] == name:
                    drawn.append((r, spec))
            shown = "; ".join(f"{r['cell']} x {r['x']:.1f} y {r['y']:.4f}"
                              for r in recs if r["name"] == name)
            print(f"{title} | {name}: {shown}")
        panels.append((title, drawn, xmax, yscale))

    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.1))
    fig.subplots_adjust(left=0.105, right=0.93, top=0.8, bottom=0.3, wspace=0.55)
    for i, (ax, (title, drawn, xmax, yscale)) in enumerate(zip(axes, panels)):
        draw(ax, drawn, xmax)
        ax.set_title(title, pad=3)
        lo = min(r["lo"] for r, _ in drawn)
        hi = max(r["hi"] for r, _ in drawn)
        if yscale == "linear":
            ymin, ymax, ticks = linear_axis(lo, hi)
            ax.set_ylim(ymin, ymax)
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        else:
            pad = 10 ** (0.06 * (math.log10(hi) - math.log10(lo)))
            ymin, ymax = lo / pad, hi * pad
            ax.set_yscale("log")
            ax.set_ylim(ymin, ymax)
            ax.set_yticks([t for t in (0.05, 0.1, 0.5, 1, 2) if ymin <= t <= ymax])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
        if i == 0:
            ax.set_ylabel("Logical error relative\nto no maintenance", labelpad=1)
    handles = [Line2D([], [], ls="", label=name, **marker_kwargs(spec)) for name, spec in APPROACHES.items()]
    handles.append(Line2D([], [], color="black", lw=0.6, ls="--",
                          label=f"Budget ({pct(BUDGET_MIN_DAY):.2f}% of time)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.5)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "fig2-tradeoff.png", dpi=300)
    fig.savefig(args.out / "fig2-tradeoff.pdf")
    print(f"wrote {args.out / 'fig2-tradeoff.png'} and {args.out / 'fig2-tradeoff.pdf'}")


if __name__ == "__main__":
    main()
