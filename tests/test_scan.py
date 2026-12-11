"""Grid expansion, cell names, the alarm threshold, run summaries and one tiny end-to-end scan."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from l332qt import scan as S

TINY = {
    "calibration": {"chips": [900], "false_alarms_per_day": 1.0},
    "grids": {
        "tiny": {
            "base": {
                "hours": 1, "rate_scales": [1.0], "k_abs": [2], "chips": [10],
                "shots": {3: 2000}, "attr_shots": {3: 2000}, "drift_profiles": ["ibm_taqe"],
                "stream": {"step_min": 15, "periods_min": [30], "init": "plain",
                           "reference": "off", "budget": 1.0},
            },
            "axes": {"distances": [3], "meas_min_per_qubit": [0.124]},
            "variants": [{"arms": ["0", "F", "S-vor1-2L", "H-thr"]}],
            "heal_thresholds": {"H-thr": [1.5]},
            "cells": {"arrivals": {}},
        },
    },
}


def configs(grid: str) -> tuple[S.Grid, list[dict]]:
    g = S.Grid.load(grid)
    cfgs = g.configs()
    for cfg in cfgs:
        cfg["stream"]["thresholds"] = [0.25]
    return g, cfgs


def test_child_grid_inherits_its_family() -> None:
    g = S.Grid.load("joint2h-ibm")
    assert g.spec["base"]["stream"]["step_min"] == 15
    assert g.spec["base"]["faults"] == "ibm_taqe"
    with pytest.raises(ValueError, match="unknown grid"):
        S.Grid.load("no-such-grid")


def test_report_cell_names() -> None:
    g, cfgs = configs("fullonly-ibm")
    names = {c["cell"] for c in S.report_configs(cfgs, g) if c["conditions"] == [S.LOGICAL]}
    assert "arrivals-2Lf0.025-nv-cd60" in names
    g, cfgs = configs("randb-ibm")
    names = {c["cell"] for c in S.report_configs(cfgs, g)}
    assert names == {f"arrivals-2Lif0.2-ss{s}-nv-cd240" for s in range(5)}
    g, cfgs = configs("sotaf3-ibm")
    assert {c["cell"] for c in S.report_configs(cfgs, g)} == {
        "R-reloc-t0.98", "R-reloc-t0.99", "R-reloc-t1", "C-insitu-p60", "C-insitu-p120"}


def test_healers_get_one_config_per_candidate_threshold() -> None:
    g, cfgs = configs("joint2h-ibm")
    tunings = {c["tuning"] for c in S.report_configs(cfgs, g) if c["conditions"] == ["H-thr"]}
    assert tunings == {f"cand:{t:g}" for t in g.heal_thresholds("H-thr")}


def test_arm0_runs_are_shared_across_reaction_settings() -> None:
    _, cfgs = configs("joint2h-ibm")
    a, b = (c for c in cfgs if c["stream"]["cooldown_min"] in (0, 60)
            and c["stream"]["vor_horizon_min"] == 240 and c["stream"]["full_bar"] == 0.025
            and c["stream"]["level_busy"] is False and c["stream"]["accept_check"] == "off"
            and c["stream"]["periods_min"] == [720])
    job0 = (10, 7, 1.0, "0", 2, 0, 0.25, False)
    job2 = (10, 7, 1.0, S.LOGICAL, 2, 0, 0.25, False)
    assert S.signature(a, job0) == S.signature(b, job0)
    assert S.signature(a, job2) != S.signature(b, job2)


def test_threshold_is_the_false_alarm_quantile() -> None:
    cal = S.Calibration({"chips": [900], "false_alarms_per_day": 1.0})
    risks = list(np.linspace(0.0, 1.0, 961))
    assert cal.threshold(risks, 15) == pytest.approx(np.quantile(risks, 1 - 15 / 1440))
    tied = [0.5] * 10
    assert cal.threshold(tied, 15) > 0.5  # ties nudged up so the tied value never fires
    with pytest.raises(ValueError):
        cal.threshold([math.nan], 15)


def test_summary_skips_step0_and_weights_by_service() -> None:
    rows = [{"epoch": 0, "ler": 9.0, "in_service": 1.0, "pause_min": 0.0},
            {"epoch": 1, "ler": 1.0, "in_service": 1.0, "pause_min": 0.0},
            {"epoch": 2, "ler": 3.0, "in_service": 0.5, "pause_min": 7.5}]
    out = S.summary(rows)
    assert out["ler_mean"] == pytest.approx((1.0 + 1.5) / 1.5)
    assert out["in_service_frac"] == pytest.approx(0.75)
    assert out["pause_min"] == 7.5


def test_filter_runs_keeps_only_the_chosen_chips_and_arms() -> None:
    _, cfgs = configs("fullonly-ibm")
    before = (list(cfgs[0]["chips"]), list(cfgs[0]["conditions"]))
    out = S.filter_runs(cfgs, chips=[900], conds=["0"])
    assert out and all(c["chips"] == [900] and c["conditions"] == ["0"] for c in out)
    assert (cfgs[0]["chips"], cfgs[0]["conditions"]) == before  # the input is untouched
    logical = S.filter_runs(cfgs, conds=[S.LOGICAL])
    assert logical and all(c["conditions"] == [S.LOGICAL] for c in logical)
    assert S.filter_runs(cfgs) is cfgs  # nothing chosen, nothing filtered
    with pytest.raises(ValueError, match="unknown chips"):
        S.filter_runs(cfgs, chips=[999])
    with pytest.raises(ValueError, match="unknown arms"):
        S.filter_runs(cfgs, conds=["no-such-arm"])


@pytest.mark.slow
def test_tiny_scan_end_to_end(tmp_path: Path) -> None:
    spec = tmp_path / "scan.yaml"
    spec.write_text(yaml.safe_dump(TINY))
    out = tmp_path / "out"
    path = S.Scan(S.Grid.load("tiny", spec), out, workers=4).run()
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert {r["condition"] for r in rows} == {"0", "F", S.LOGICAL, "H-thr"}
    assert all(0.0 < float(r["ler_mean"]) < 0.5 for r in rows)
    assert (out / "calibration.csv").read_text().count("\n") == 2
