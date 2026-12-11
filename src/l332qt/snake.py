"""Frequency-allocation problem (Klimov-style estimator) and the Snake optimiser.

The variables are one idle frequency per qubit (0..N-1) and one CZ interaction frequency per
coupler (N..N+C-1) on a 5 MHz grid. Gates: 1Q gate of qubit q (g=q), CZ of coupler c (g=N+c), idle of qubit q
(g=N+C+q). Physical cost = sum_g n_g e_g (expected frequency-dependent faults per experiment);
weighted cost = sum_g w_g n_g e_g with w_g from error attribution.

Snake: a compact reimplementation of Klimov et al. 2020 (Algorithm 1) and 2024 (SI V.C):
- a thread traverses the variable graph breadth-first from a seed variable; at each step it
  jointly optimises the not yet calibrated variables within scope S of the current one, with
  the Snake estimator restricted to terms whose variables are all calibrated or in the block;
- the inner optimiser is exhaustive below 3 dimensions and a stochastic global optimiser
  (basin hopping with a coordinate-descent local step, one of the optimisers Klimov lists) from
  3 dimensions up;
- after the thread, block coordinate descent sweeps (Zhao et al. 2026, Algorithm 1) re-optimise
  scope-S blocks with all other variables fixed, until a sweep changes nothing (converged for
  that scope and inner seed) or the evaluation budget is spent.
One evaluation = one candidate configuration scored; the counter is exact and enforced.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from l332qt import device as D


@dataclass
class Terms:
    """Pairwise terms f(x_u + ou - x_v - ov), each charged to one gate."""

    u: np.ndarray
    ou: np.ndarray
    v: np.ndarray
    ov: np.ndarray
    w: np.ndarray
    amp: np.ndarray
    gate: np.ndarray


@dataclass
class Local:
    soff: np.ndarray
    other: np.ndarray
    ooff: np.ndarray
    w2: np.ndarray
    wt: np.ndarray


def lsum(dlt, w2):
    """Collision Lorentzians at 0 and +-eta (|1>-|2> transitions, matrix element sqrt 2)."""
    return (
        w2 / (w2 + dlt**2)
        + 2.0 * w2 / (w2 + (dlt - D.ETA) ** 2)
        + 2.0 * w2 / (w2 + (dlt + D.ETA) ** 2)
    )


class Problem:
    def __init__(
        self,
        lay: D.Layout,
        chip: D.Chip,
        scales: dict[str, float],
        weights: np.ndarray | None = None,
    ):
        self.lay, self.chip, self.scales = lay, chip, scales
        N, C = lay.N, lay.C
        self.N, self.C, self.nvar, self.G = N, C, N + C, 2 * N + C
        fm = chip.fmax
        hi = np.where(fm[lay.couplers[:, 0]] >= fm[lay.couplers[:, 1]], 0, 1)
        self.c_hi = lay.couplers[np.arange(C), hi]
        self.c_lo = lay.couplers[np.arange(C), 1 - hi]
        grids = [
            np.round(np.arange(fm[q] - D.IDLE_BW, fm[q] + 1e-9, D.STEP), 6)
            for q in range(N)
        ]
        for c in range(C):
            top = min(fm[self.c_hi[c]] - D.ETA / 2, fm[self.c_lo[c]] + D.ETA / 2)
            grids.append(np.round(np.arange(top - D.INT_BW, top + 1e-9, D.STEP), 6))
        self.grids = grids
        self.K = np.array([len(g) for g in grids])
        kmax = self.K.max()
        self.gate_type = np.array(["sq"] * N + ["cz"] * C + ["idle"] * N)
        self.gate_count = np.concatenate([lay.n1q, lay.ncz, lay.nidle]).astype(float)
        self.gate_scale = np.array([scales[t] for t in self.gate_type])
        self.gate_var = np.concatenate([np.arange(N), N + np.arange(C), np.arange(N)])
        self.weights = (
            np.ones(self.G) if weights is None else np.asarray(weights, dtype=float)
        )
        if self.weights.shape != (self.G,):
            raise ValueError(f"weights must have shape ({self.G},)")
        # True minus commanded frequency per qubit (drift freq_drift); None when absent.
        self.qdf = chip.df if chip.df.size else None
        sh = (lambda q: None) if self.qdf is None else (lambda q: self.qdf[q])
        raw = np.full((self.G, kmax), np.nan)
        for q in range(N):
            raw[q, : self.K[q]] = D.coherence_err(
                chip, q, grids[q], D.T1Q_US, shift=sh(q)
            )
            raw[N + C + q, : self.K[q]] = D.coherence_err(
                chip, q, grids[q], D.TIDLE_US, D.DD_FACTOR, shift=sh(q)
            )
        for c in range(C):
            g = grids[N + c]
            hi, lo = self.c_hi[c], self.c_lo[c]
            e = D.coherence_err(chip, hi, g + D.ETA / 2, D.TCZ_US, shift=sh(hi))
            e = e + D.coherence_err(chip, lo, g - D.ETA / 2, D.TCZ_US, shift=sh(lo))
            raw[N + c, : self.K[N + c]] = e
        self.raw_unary = raw
        self.obj_unary = np.zeros((self.nvar, kmax))
        wg = self.gate_count * self.gate_scale * self.weights
        for g in range(self.G):
            self.obj_unary[self.gate_var[g]] += wg[g] * raw[g]
        self._build_terms()

    def reweighted(self, weights: np.ndarray | None) -> Problem:
        return Problem(self.lay, self.chip, self.scales, weights)

    def _build_terms(self) -> None:
        lay, N = self.lay, self.N
        # Collisions are between true frequencies: each side carries its qubit's offset.
        z = (lambda q: 0.0) if self.qdf is None else (lambda q: float(self.qdf[q]))
        keys = ("u", "ou", "v", "ov", "w", "amp", "gate")
        L = {k: [] for k in keys}
        Q = {k: [] for k in keys}
        lq: list[tuple[int, int]] = []

        def add(dct, *vals):
            for k, x in zip(keys, vals, strict=True):
                dct[k].append(x)

        for pairs, chi, w in (
            (lay.nn, D.CHI_SQ_NN, D.W_SQ_NN),
            (lay.nnn, D.CHI_SQ_NNN, D.W_SQ_NNN),
        ):
            for i, j in pairs:
                add(L, i, z(i), j, z(j), w, chi, i)
                add(L, j, z(j), i, z(i), w, chi, j)
                lq += [(i, j), (j, i)]
        nbrs: list[list[int]] = [[] for _ in range(N)]
        for i, j in lay.nn:
            nbrs[i].append(j)
            nbrs[j].append(i)
        self.qnbrs = nbrs
        role_off: dict[tuple[Any, Any], float] = {}
        for c in range(self.C):
            role_off[(c, self.c_hi[c])] = D.ETA / 2
            role_off[(c, self.c_lo[c])] = -D.ETA / 2
        self.role_off = role_off
        for layer in range(4):
            active = {}
            for c in np.flatnonzero(lay.cz_layer == layer):
                for q in lay.couplers[c]:
                    active[q] = c
            for c in np.flatnonzero(lay.cz_layer == layer):
                for a in lay.couplers[c]:
                    oa = role_off[(c, a)]
                    for k in nbrs[a]:
                        if k in lay.couplers[c]:
                            continue
                        if k in active:
                            c2 = active[k]
                            add(
                                L,
                                N + c,
                                oa + z(a),
                                N + c2,
                                role_off[(c2, k)] + z(k),
                                D.W_CZ,
                                D.CHI_CZ,
                                N + c,
                            )
                        else:
                            add(L, N + c, oa + z(a), k, z(k), D.W_CZ, D.CHI_CZ, N + c)
                        lq.append((int(a), int(k)))
                    add(Q, N + c, oa, a, 0.0, 0.0, D.KAPPA_PD, N + c)

        def mk(dct):
            return Terms(
                *(
                    np.array(
                        dct[k], dtype=float if k in ("ou", "ov", "w", "amp") else int
                    )
                    for k in keys
                )
            )

        self.L, self.Q = mk(L), mk(Q)
        self.L_qubits = np.array(lq, dtype=int).reshape(-1, 2)
        self.Lwt = self._term_weight(self.L)
        self.Qwt = self._term_weight(self.Q)
        self.Lloc = self._localise(self.L, self.Lwt)
        self.Qloc = self._localise(self.Q, self.Qwt)
        inc: list[list[int]] = [[] for _ in range(self.nvar)]
        for c, (a, b) in enumerate(self.lay.couplers):
            inc[a].append(self.N + c)
            inc[b].append(self.N + c)
            inc[self.N + c] += [int(a), int(b)]
        self.inc = inc
        self._bt: dict[tuple[int, ...], tuple] = {}

    def _term_weight(self, T: Terms) -> np.ndarray:
        return (
            self.gate_count[T.gate]
            * self.gate_scale[T.gate]
            * self.weights[T.gate]
            * T.amp
        )

    def _localise(self, T: Terms, wt: np.ndarray) -> list[Local]:
        out = []
        for var in range(self.nvar):
            a = np.flatnonzero(T.u == var)
            b = np.flatnonzero(T.v == var)
            out.append(
                Local(
                    soff=np.concatenate([T.ou[a], T.ov[b]]),
                    other=np.concatenate([T.v[a], T.u[b]]),
                    ooff=np.concatenate([T.ov[a], T.ou[b]]),
                    w2=np.concatenate([T.w[a], T.w[b]]) ** 2,
                    wt=np.concatenate([wt[a], wt[b]]),
                )
            )
        return out

    # ---- evaluation ------------------------------------------------------------------------
    def freqs(self, idx: np.ndarray) -> np.ndarray:
        return np.array([self.grids[v][idx[v]] for v in range(self.nvar)])

    def local(
        self, var: int, cand: np.ndarray, f: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Weighted cost terms touching `var` for each candidate grid index, others fixed at f.
        With `mask`, pair terms whose other variable is not in the mask are left out (Snake
        estimator during a thread)."""
        x = self.grids[var][cand]
        val = self.obj_unary[var, cand].copy()
        for lo, quad in ((self.Lloc[var], False), (self.Qloc[var], True)):
            if not lo.wt.size:
                continue
            wt = lo.wt if mask is None else lo.wt * mask[lo.other]
            dlt = x[:, None] + lo.soff[None, :] - (f[lo.other] + lo.ooff)[None, :]
            val += (wt[None, :] * (dlt**2 if quad else lsum(dlt, lo.w2[None, :]))).sum(
                1
            )
        return val

    def _block_terms(self, block: tuple[int, ...]):
        if block not in self._bt:
            pos = np.full(self.nvar, -1)
            pos[list(block)] = np.arange(len(block))
            out = []
            for T, wt, quad in ((self.L, self.Lwt, False), (self.Q, self.Qwt, True)):
                s = (pos[T.u] >= 0) | (pos[T.v] >= 0)
                out.append(
                    (
                        pos[T.u[s]],
                        pos[T.v[s]],
                        T.u[s],
                        T.v[s],
                        T.ou[s],
                        T.ov[s],
                        T.w[s] ** 2,
                        wt[s],
                        quad,
                    )
                )
            self._bt[block] = tuple(out)
        return self._bt[block]

    def block_cost(
        self,
        block: tuple[int, ...],
        X: np.ndarray,
        f: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Weighted cost of all terms touching `block` for candidate rows X (M, b) of grid indices."""
        x = np.stack([self.grids[v][X[:, j]] for j, v in enumerate(block)], axis=1)
        val = sum(self.obj_unary[v, X[:, j]] for j, v in enumerate(block))
        for pu, pv, u, v, ou, ov, w2, wt, quad in self._block_terms(block):
            if not wt.size:
                continue
            fu = np.where(pu >= 0, x[:, np.maximum(pu, 0)], f[u])
            fv = np.where(pv >= 0, x[:, np.maximum(pv, 0)], f[v])
            w = wt if mask is None else wt * (mask[u] & mask[v])
            dlt = fu + ou - fv - ov
            val = val + (w[None, :] * (dlt**2 if quad else lsum(dlt, w2[None, :]))).sum(
                1
            )
        return val

    def gate_errors(self, idx: np.ndarray) -> np.ndarray:
        """Per-gate error probability, shape (G,). Independent of the cost weights."""
        f = self.freqs(idx)
        e = self.raw_unary[np.arange(self.G), idx[self.gate_var]].copy()
        T = self.L
        dlt = f[T.u] + T.ou - f[T.v] - T.ov
        e += np.bincount(T.gate, T.amp * lsum(dlt, T.w**2), minlength=self.G)
        T = self.Q
        dlt = f[T.u] + T.ou - f[T.v] - T.ov
        e += np.bincount(T.gate, T.amp * dlt**2, minlength=self.G)
        e = e * self.gate_scale
        ch = self.chip
        if ch.sq_factor.size:
            e[: self.N] = e[: self.N] * ch.sq_factor
        if (
            ch.err_sq.size
        ):  # control miscalibration: frequency-independent, after scaling
            e[: self.N] += ch.err_sq
            e[self.N : self.N + self.C] += ch.err_cz
        if ch.gate_add.size:
            e[: self.N + self.C] = e[: self.N + self.C] + ch.gate_add
        return e

    def phys_cost(self, idx: np.ndarray) -> float:
        return float((self.gate_count * self.gate_errors(idx)).sum())

    def objective(self, idx: np.ndarray) -> float:
        return float((self.weights * self.gate_count * self.gate_errors(idx)).sum())

    def split(self, e: np.ndarray):
        N, C = self.N, self.C
        return e[:N], e[N : N + C], e[N + C :]

    def qubit_phys_error(self, idx: np.ndarray) -> np.ndarray:
        """Expected faults per experiment touching each qubit (CZ split evenly): healing's ranking."""
        e1, ecz, eid = self.split(self.gate_errors(idx))
        lay = self.lay
        out = lay.n1q * e1 + lay.nidle * eid
        np.add.at(out, lay.couplers[:, 0], 0.5 * lay.ncz * ecz)
        np.add.at(out, lay.couplers[:, 1], 0.5 * lay.ncz * ecz)
        return out

    def operating_freqs(self, idx: np.ndarray) -> list[np.ndarray]:
        """Frequencies each qubit visits: its idle and its side of every CZ interaction."""
        f = self.freqs(idx)
        ops = [[f[q]] for q in range(self.N)]
        for c, (a, b) in enumerate(self.lay.couplers):
            for q in (a, b):
                ops[q].append(f[self.N + c] + self.role_off[(c, q)])
        return [np.array(o) for o in ops]

    # ---- graph helpers ---------------------------------------------------------------------
    def nbhd(self, var: int, scope: int) -> tuple[int, ...]:
        """Variables within scope-1 hops of `var` in the idle-interaction incidence graph
        (scope 1, 2, 3, 4 -> at most 1, 5, 9, 21 dimensions, as in Klimov 2024 SI V.C.3)."""
        seen = {int(var): 0}
        dq = deque([int(var)])
        while dq:
            x = dq.popleft()
            if seen[x] >= scope - 1:
                continue
            for y in self.inc[x]:
                if y not in seen:
                    seen[y] = seen[x] + 1
                    dq.append(y)
        return tuple(sorted(seen, key=lambda v: (seen[v], v)))

    def var_order(self, start: int) -> list[int]:
        """Breadth-first traversal of all variables from the seed variable."""
        seen, order, dq = {int(start)}, [], deque([int(start)])
        while dq:
            x = dq.popleft()
            order.append(x)
            for y in self.inc[x]:
                if y not in seen:
                    seen.add(y)
                    dq.append(y)
        return order

    def centres(self, scope: int, start: int, qubits=None) -> list[int]:
        """Block centres in traversal order: every variable at scope 1, qubits only at scope >= 2
        (a qubit's scope-2 block already holds its idle and all its interactions)."""
        order = self.var_order(start)
        if qubits is not None:
            sel = set(int(q) for q in qubits)
            if scope == 1:
                sel = set().union(*(self.nbhd(q, 2) for q in sel))
                return [v for v in order if v in sel]
            return [v for v in order if v in sel]
        return order if scope == 1 else [v for v in order if v < self.N]

    def free_vars(self, qubits, scope: int) -> np.ndarray:
        """Variables freed when re-tuning `qubits` at `scope`: the union of their scope blocks
        (scope <= 2: the idle and its hinged interactions, as Klimov SI VIII C requires)."""
        free = np.zeros(self.nvar, bool)
        for q in qubits:
            free[list(self.nbhd(int(q), max(scope, 2)))] = True
        return free

    def initial_idx(self) -> np.ndarray:
        """Default start: idles 100 MHz below f_max, interactions mid-window."""
        idx = np.zeros(self.nvar, dtype=int)
        for q in range(self.N):
            idx[q] = self.K[q] - 1 - int(round(0.1 / D.STEP))
        for c in range(self.C):
            idx[self.N + c] = self.K[self.N + c] // 2
        return idx

    def random_idx(self, rng: np.random.Generator) -> np.ndarray:
        return np.array([rng.integers(self.K[v]) for v in range(self.nvar)])


class Snake:
    """Snake with an exact evaluation counter; see the module docstring."""

    def __init__(
        self,
        prob: Problem,
        idx0: np.ndarray,
        budget: float = np.inf,
        rng: np.random.Generator | None = None,
        *,
        hop_factor: float = 0.5,
        radius: int = 30,
    ):
        self.p = prob
        self.idx = np.array(idx0, dtype=int).copy()
        self.f = prob.freqs(self.idx)
        self.evals = 0
        self.budget = budget
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.hop_factor = hop_factor
        self.radius = radius
        self.sweeps = 0
        self.converged = False
        self.thread_evals = 0

    def left(self) -> float:
        return self.budget - self.evals

    def _set(self, v: int, k: int) -> None:
        self.idx[v] = k
        self.f[v] = self.p.grids[v][k]

    @property
    def obj(self) -> float:
        return self.p.objective(self.idx)

    def scan(self, v: int, mask=None) -> float:
        """Exhaustive 1D scan (truncated to the nearest grid points if the budget runs out)."""
        rem = self.left()
        if rem <= 0:
            return 0.0
        K, cur = self.p.K[v], self.idx[v]
        cand = (
            np.arange(K)
            if rem >= K
            else np.argsort(np.abs(np.arange(K) - cur), kind="stable")[: int(rem)]
        )
        vals = self.p.local(v, cand, self.f, mask)
        self.evals += len(cand)
        cur_val = vals[np.flatnonzero(cand == cur)[0]]
        b = int(np.argmin(vals))
        if vals[b] < cur_val - 1e-15:
            self._set(v, int(cand[b]))
            return float(vals[b] - cur_val)
        return 0.0

    def exhaust2(self, block: tuple[int, ...], mask=None) -> float:
        u, v = block
        Ku, Kv = self.p.K[u], self.p.K[v]
        if self.left() < Ku * Kv:
            return self.cd(block, mask)
        X = np.stack(
            np.meshgrid(np.arange(Ku), np.arange(Kv), indexing="ij"), axis=-1
        ).reshape(-1, 2)
        vals = self.p.block_cost(block, X, self.f, mask)
        self.evals += len(X)
        cur_val = vals[self.idx[u] * Kv + self.idx[v]]
        b = int(np.argmin(vals))
        if vals[b] < cur_val - 1e-15:
            self._set(u, int(X[b, 0]))
            self._set(v, int(X[b, 1]))
            return float(vals[b] - cur_val)
        return 0.0

    def cd(self, block, mask=None, max_passes: int = 3) -> float:
        tot = 0.0
        for _ in range(max_passes):
            dp = 0.0
            for v in block:
                if self.left() <= 0:
                    return tot + dp
                dp += self.scan(v, mask)
            tot += dp
            if dp == 0.0:
                break
        return tot

    def hop(self, block, mask=None) -> float:
        """One basin-hopping step: perturb part of the block, descend, keep only if better."""
        if self.left() <= 0:
            return 0.0
        b = len(block)
        pick = self.rng.random(b) < 0.5
        if pick.sum() < 2:
            pick[self.rng.choice(b, 2, replace=False)] = True
        old = self.idx[list(block)].copy()
        new = old.copy()
        for j in np.flatnonzero(pick):
            v = block[j]
            new[j] = int(
                np.clip(
                    old[j] + self.rng.integers(-self.radius, self.radius + 1),
                    0,
                    self.p.K[v] - 1,
                )
            )
        vals = self.p.block_cost(block, np.stack([old, new]), self.f, mask)
        self.evals += 1
        for j, v in enumerate(block):
            self._set(v, int(new[j]))
        delta = float(vals[1] - vals[0]) + self.cd(block, mask)
        if delta >= -1e-15:
            for j, v in enumerate(block):
                self._set(v, int(old[j]))
            return 0.0
        return delta

    def optimise_block(self, block, mask=None, hops: bool = True) -> float:
        b = len(block)
        if b == 1:
            return self.scan(block[0], mask)
        if b == 2:
            return self.exhaust2(block, mask)
        delta = self.cd(block, mask)
        if hops:
            for _ in range(int(np.ceil(self.hop_factor * b))):
                if self.left() <= 0:
                    break
                delta += self.hop(block, mask)
        return delta

    def thread(self, start: int, scope: int) -> Snake:
        """One Snake thread from seed variable `start`: every variable calibrated once."""
        cal = np.zeros(self.p.nvar, bool)
        for c in self.p.var_order(start):
            if cal[c] or self.left() <= 0:
                continue
            block = tuple(v for v in self.p.nbhd(c, scope) if not cal[v])
            mask = cal.copy()
            mask[list(block)] = True
            self.optimise_block(block, mask)
            cal[list(block)] = True
        self.thread_evals = self.evals
        return self

    def sweep_blocks(
        self, centres, scope: int, free: np.ndarray | None = None
    ) -> list[tuple[int, ...]]:
        blocks, seen = [], set()
        for c in centres:
            b = tuple(v for v in self.p.nbhd(c, scope) if free is None or free[v])
            if b and b not in seen:
                seen.add(b)
                blocks.append(b)
        return blocks

    def sweep(self, blocks, hops: bool = True, rtol: float = 1e-9) -> bool:
        """One block coordinate descent sweep; True if any block improved by more than rtol."""
        thr = rtol * abs(self.p.objective(self.idx))
        improved = False
        for b in blocks:
            if self.left() <= 0:
                break
            if self.optimise_block(b, None, hops) < -thr:
                improved = True
        self.sweeps += 1
        return improved

    def run(
        self,
        centres,
        scope: int,
        free: np.ndarray | None = None,
        until: str = "converged",
        max_sweeps: int = 40,
    ) -> Snake:
        """Sweep scope-S blocks around `centres` (others frozen outside `free`) until converged
        (`until="converged"`) or until the budget is spent (`until="budget"`)."""
        blocks = self.sweep_blocks(centres, scope, free)
        if until not in ("converged", "budget"):
            raise ValueError(f"until must be 'converged' or 'budget', not {until!r}")
        if until == "budget" and not np.isfinite(self.budget):
            raise ValueError("until='budget' needs a finite budget")
        n = 0
        while self.left() > 0 and (n < max_sweeps or until == "budget"):
            improved = self.sweep(blocks)
            n += 1
            if not improved and self.left() > 0:
                self.converged = True
                if until == "converged":
                    break
        return self
