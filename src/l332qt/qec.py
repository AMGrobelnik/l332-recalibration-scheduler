"""Logical error per round (Stim + PyMatching, X and Z memory) and Shao-Liu error attribution.

Attribution follows Shao and Liu 2026 (arXiv:2610.03399), Sec. III: the sensitivity of the
logical failure probability to component alpha is S_alpha = E[L * s_alpha(E_alpha)] with the
score s = d/dlambda log pi(e; lambda), estimated from the same decoded Monte Carlo shots that
estimate P_L (their Eq. 16). We apply the estimator to the errors of Stim's detector error model
(DEM): each DEM error e is an independent Bernoulli(p_e), so s = 1/p_e if it fired and
-1/(1-p_e) if not. Circuit faults with identical detector and observable symptoms are merged in
the DEM and are indistinguishable to the decoder, so the chain rule gives each underlying
circuit fault the sensitivity S_e (1-2p_e)/(1-2p_loc). A gate component's sensitivity
S_g = dP_L/dp_g sums over its fault locations, each Pauli carrying p_g / n_pauli; its linearised
marginal risk is R_g = p_g S_g (their Eqs. 6, 8, 9). Scores are averaged over the X and Z
memories, as Shao and Liu and the Willow paper average over the logical bases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymatching
import stim
from l332qt import device as D
from l332qt.snake import Problem

N_PAULI = {"DEPOLARIZE1": 3, "DEPOLARIZE2": 15, "X_ERROR": 1}


def circuits_for(
    prob: Problem,
    idx: np.ndarray,
    gate_errors: np.ndarray | None = None,
    *,
    p_meas: float | np.ndarray | None = None,
):
    """Noisy memory circuits; readout error `p_meas` defaults to the device's (Chip.p_meas, or
    the constant P_MEAS when the device has none)."""
    e = prob.gate_errors(idx) if gate_errors is None else gate_errors
    e1, ecz, eid = prob.split(e)
    if p_meas is None:
        p_meas = prob.chip.p_meas if prob.chip.p_meas.size else D.P_MEAS
    return {
        b: D.noisy_circuit(prob.lay, b, e1, ecz, eid, p_meas=p_meas) for b in D.BASES
    }


def count_failures(
    circ: stim.Circuit, shots: int, seed: int, batch: int = 200_000
) -> int:
    """Logical failures over `shots` memory experiments, decoded on the true DEM."""
    dem = circ.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    sampler = circ.compile_detector_sampler(seed=seed)
    fails, done = 0, 0
    while done < shots:
        b = min(batch, shots - done)
        det, obs = sampler.sample(b, separate_observables=True)
        fails += int((m.decode_batch(det) != obs).any(axis=1).sum())
        done += b
    return fails


SATURATED = 0.5  # per-experiment failure rate of a randomised logical qubit


def per_round(p_shot, rounds: int):
    """Logical error per round from the per-experiment failure probability.

    1 - 2 p = (1 - 2 e)^rounds has no solution e in [0, 0.5] for p > 0.5 (the power is NaN), yet a
    sampled rate scatters above 0.5 once the logical qubit is randomised (true p = 0.5). Such a rate
    is read as p = 0.5, so e = 0.5; `saturated` counts where that happened."""
    p = np.minimum(np.asarray(p_shot, dtype=float), SATURATED)
    return 0.5 * (1.0 - (1.0 - 2.0 * p) ** (1.0 / rounds))


def saturated(fails: dict, shots: int) -> int:
    """Bases whose sampled per-experiment failure rate reached `SATURATED` (logical randomised)."""
    return sum(int(f / shots >= SATURATED) for f in fails.values())


def ler(
    prob: Problem,
    idx: np.ndarray,
    shots: int,
    seed: int,
    gate_errors: np.ndarray | None = None,
) -> dict:
    """Failures per basis; the same `seed` for every arm of a chip keeps the comparison paired."""
    circs = circuits_for(prob, idx, gate_errors)
    fails = {
        b: count_failures(circs[b][0], shots, seed + i) for i, b in enumerate(D.BASES)
    }
    eps = float(
        np.mean([per_round(fails[b] / shots, prob.lay.rounds) for b in D.BASES])
    )
    return {"fails": fails, "shots": shots, "ler_round": eps,
            "saturated": saturated(fails, shots)}


def _key(targets) -> frozenset:
    s: set = set()
    for t in targets:
        if t.is_separator():
            continue
        s ^= {("D", t.val) if t.is_relative_detector_id() else ("L", t.val)}
    return frozenset(s)


@dataclass
class Attribution:
    S_g: np.ndarray  # (G,) dP_L / dp_g per gate, mean over the X and Z memories
    R_g: np.ndarray  # (G,) linearised marginal risk p_g S_g
    R_q: (
        np.ndarray
    )  # (N,) per qubit: its 1Q and idle gates plus half of each of its CZs
    S_q: np.ndarray  # (N,) the same aggregation of sensitivities
    p_fail: float  # per-experiment failure probability, mean over bases
    shots: int
    linear_check: float  # sum_e p_e S_e / P_L (order-one sanity number, not exact)


def _attribute_basis(
    prob: Problem,
    circ: stim.Circuit,
    kinds,
    gate_err: np.ndarray,
    shots: int,
    *,
    seed: int,
    batch: int = 20_000,
    estimator: str = "score",
):
    dem = circ.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    sampler = dem.compile_sampler(seed=seed)
    errs = [x for x in dem.flattened() if x.type == "error"]
    p_e = np.array([x.args_copy()[0] for x in errs])
    fired = np.zeros(len(errs), np.int64)
    fired_fail = np.zeros(len(errs), np.int64)
    nfail, done = 0, 0
    while done < shots:
        b = min(batch, shots - done)
        det, obs, err = sampler.sample(b, return_errors=True)
        fail = (m.decode_batch(det) != obs).any(axis=1)
        fired += err.sum(axis=0)
        fired_fail += err[fail].sum(axis=0)
        nfail += int(fail.sum())
        done += b
    if estimator == "score":  # Shao-Liu Eq. 16 with the Bernoulli score
        s_e = (fired_fail / p_e - (nfail - fired_fail) / (1.0 - p_e)) / shots
    elif estimator == "conditional":  # Eq. 5, P(L | fired) - P(L | not fired)
        with np.errstate(invalid="ignore", divide="ignore"):
            s_e = fired_fail / np.maximum(fired, 1) - (nfail - fired_fail) / np.maximum(
                shots - fired, 1
            )
        s_e[fired == 0] = 0.0
    else:
        raise ValueError(estimator)
    by_key: dict = {}
    for i, inst in enumerate(errs):
        by_key.setdefault(_key(inst.targets_copy()), []).append(i)
    expl = circ.explain_detector_error_model_errors(
        dem_filter=dem, reduce_to_one_representative_error=False
    )
    N, C = prob.N, prob.C
    S_g = np.zeros(prob.G)
    for ex in expl:
        ids = by_key.get(_key([t.dem_target for t in ex.dem_error_terms]))
        if not ids:
            continue
        s, pe = float(np.mean(s_e[ids])), float(np.mean(p_e[ids]))
        for loc in ex.circuit_error_locations:
            kind = kinds[loc.stack_frames[0].instruction_offset]
            if kind is None or kind[0] not in ("sq", "cz", "idle"):
                continue
            it = loc.instruction_targets
            npl = N_PAULI[it.gate]
            p_loc = it.args[0] / npl
            g = (
                kind[1]
                if kind[0] == "sq"
                else (N + kind[1] if kind[0] == "cz" else N + C + kind[1])
            )
            S_g[g] += s * (1 - 2 * pe) / (1 - 2 * p_loc) / npl
    return S_g, nfail / shots, float((p_e * s_e).sum())


def attribute(
    prob: Problem,
    idx: np.ndarray,
    shots: int,
    seed: int,
    estimator: str = "score",
    *,
    gate_errors: np.ndarray | None = None,
    p_meas: float | np.ndarray | None = None,
) -> Attribution:
    """Sensitivities of the logical failure to each gate; `p_meas` is the readout error of the
    circuit (default: the device's, see `circuits_for`)."""
    e = prob.gate_errors(idx) if gate_errors is None else gate_errors
    circs = circuits_for(prob, idx, e, p_meas=p_meas)
    res = [
        _attribute_basis(
            prob,
            circs[b][0],
            circs[b][1],
            e,
            shots,
            seed=seed + 17 * i,
            estimator=estimator,
        )
        for i, b in enumerate(D.BASES)
    ]
    S_g = np.mean([r[0] for r in res], axis=0)
    p_fail = float(np.mean([r[1] for r in res]))
    lin = float(np.mean([r[2] for r in res]))
    R_g = np.minimum(e, D.P_MAX) * S_g
    lay = prob.lay
    N, C = prob.N, prob.C

    def per_qubit(x):
        q = x[:N] + x[N + C :]
        np.add.at(q, lay.couplers[:, 0], 0.5 * x[N : N + C])
        np.add.at(q, lay.couplers[:, 1], 0.5 * x[N : N + C])
        return q

    return Attribution(
        S_g=S_g,
        R_g=R_g,
        R_q=per_qubit(R_g),
        S_q=per_qubit(S_g),
        p_fail=p_fail,
        shots=shots,
        linear_check=lin / max(p_fail, 1e-300),
    )


def attribution_weights(
    prob: Problem,
    idx: np.ndarray,
    att: Attribution,
    floor: float = 0.05,
    *,
    gate_errors: np.ndarray | None = None,
) -> np.ndarray:
    """Per-gate cost weights so that the weighted cost sum_g w_g n_g e_g is proportional to the
    first-order expansion sum_g S_g e_g of the logical failure probability: w_g = S_g / n_g.
    Monte Carlo noise can make a small S_g negative; weights are floored at `floor` x their mean.
    Gates absent from the circuit (n_g = 0) get weight 0. Normalised so that the weighted cost
    equals the physical cost at `idx`, with the gate errors of `gate_errors` (default: the true
    errors of `prob` at `idx`; pass the calibration-time errors to avoid reading the device)."""
    used = prob.gate_count > 0
    w = np.zeros(prob.G)
    w[used] = att.S_g[used] / prob.gate_count[used]
    w[used] = np.maximum(w[used], floor * w[used].mean())
    err = prob.gate_errors(idx) if gate_errors is None else gate_errors
    e = prob.gate_count * err
    return w * e.sum() / (w * e).sum()
