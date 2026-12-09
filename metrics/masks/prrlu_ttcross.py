"""Oracle TT-cross with accumulative, full-search prrLU pivot updates.

Reference: Núñez Fernández et al., arXiv:2407.02454v3, §§3.3 and 4.3.3.
This is the append-only, two-site version, not the paper's reset variant.
At each bond visit we add at most one maximum-modulus local Schur pivot.
Existing pivots and their LU factors are retained. No QR, SVD, maxvol,
TT rounding, explicit pivot inverse, or dense tensor construction.

This is a new standalone consolidation, not an unchanged repository file.
Our earlier implementations in the turbulence project, Scale-Space-with-TN
(vendor/fast_prrlu_cross.py), and RobusTT (two_site_cross.py) use reset
sweeps or rebuild the local factorization. Here a bond's LU persists.
Only full local search is implemented; this is not a rook-search port.
Requires NumPy and SciPy. Run this file directly for a small example.
"""
from dataclasses import dataclass
from math import prod
from operator import index

import numpy as np
from scipy.linalg import solve_triangular


@dataclass(frozen=True)
class Pivot:
    """One appended pivot; bond is the number of modes in its prefix."""
    sweep: int                     # 0 marks initialization
    bond: int                      # 1 through len(shape)-1
    prefix: tuple[int, ...]
    suffix: tuple[int, ...]
    schur_value: complex | float


@dataclass
class Result:
    cores: list[np.ndarray]
    left: tuple                   # left[k]: selected prefixes of length k
    right: tuple                  # right[k]: selected suffixes of length d-k
    pivots: tuple[Pivot, ...]
    rank_history: tuple
    unique_fit_queries: int
    validation_queries: int
    relative_validation_error: float | None
    max_validation_error: float | None
    stop_reason: str
    zero_on_initial_probes: bool
    max_last_sweep_residual: float | None  # largest pre-update residual seen in last sweep
    sweeps: int = 0
    validation_history: tuple = ()
    worsening_increases: int = 0
    returned_iterate: str = 'last'

    @property
    def ranks(self):
        return (1, *(g.shape[2] for g in self.cores))

    def evaluate(self, indices):
        return evaluate(self.cores, indices)


def evaluate(cores, indices):
    """Contract at one multi-index or an (m, d) batch, not on a full grid."""
    q = np.asarray(indices)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    if q.ndim != 2 or q.shape[1] != len(cores):
        raise ValueError("indices must have shape (m, len(cores))")
    if q.dtype.kind not in "iu":
        raise TypeError("indices must be integers")
    state = np.ones((len(q), 1), dtype=np.result_type(*cores))
    for k, g in enumerate(cores):
        if np.any(q[:, k] < 0) or np.any(q[:, k] >= g.shape[1]):
            raise IndexError(f"mode {k} index out of range")
        local = g[:, q[:, k], :].transpose(1, 0, 2)
        state = np.einsum("mi,mij->mj", state, local)
    return state[0, 0] if single else state[:, 0]


class _Oracle:
    def __init__(self, fn, dtype):
        self.fn = fn
        self.cache = {}
        self.dtype = None if dtype is None else np.dtype(dtype)
        self.scale = 0.0

    def raw(self, keys):
        out = np.asarray(self.fn(np.asarray(keys, dtype=np.int64)))
        if out.shape != (len(keys),) or out.dtype.kind not in "iufcb":
            raise ValueError("oracle must return one finite numerical value per row")
        if self.dtype is None:
            self.dtype = np.dtype(np.complex128 if np.iscomplexobj(out) else np.float64)
        if np.iscomplexobj(out) and self.dtype.kind != "c":
            raise TypeError("complex oracle requires dtype=complex when not inferred")
        out = out.astype(self.dtype, copy=False)
        if not np.all(np.isfinite(out)):
            raise ValueError("oracle returned nonfinite values")
        return out

    def values(self, keys):
        keys = list(keys)
        new = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if new:
            out = self.raw(new)
            self.scale = max(self.scale, float(np.max(np.abs(out))))
            self.cache.update(zip(new, out))
        return np.asarray([self.cache[k] for k in keys], dtype=self.dtype)

    def block(self, rows, cols):
        return self.values(a + b for a in rows for b in cols).reshape(
            len(rows), len(cols)
        )


class _Bond:
    """Ordered skeleton and P = L U, with unit lower triangular L."""
    def __init__(self, prefix, suffix, value, dtype):
        self.left = [prefix]
        self.right = [suffix]
        self.L = np.ones((1, 1), dtype=dtype)
        self.U = np.array([[value]], dtype=dtype)

    @property
    def rank(self):
        return len(self.left)

    def right_U(self, X):
        return solve_triangular(self.U.T, X.T, lower=True).T

    def left_L(self, X):
        return solve_triangular(self.L, X, lower=True, unit_diagonal=True)

    def visit(self, oracle, rows, cols, cap, rtol, atol):
        # Remove already accepted rows/columns only from the candidate pool.
        old_i, old_j = set(self.left), set(self.right)
        rows = [i for i in rows if i not in old_i]
        cols = [j for j in cols if j not in old_j]
        if not rows or not cols:
            return 0.0, None

        lower = self.right_U(oracle.block(rows, self.right))
        upper = self.left_L(oracle.block(self.left, cols))
        S = oracle.block(rows, cols) - lower @ upper
        if not np.all(np.isfinite(S)):
            raise FloatingPointError("nonfinite Schur complement; try a stronger seed")
        i, j = np.unravel_index(np.argmax(np.abs(S)), S.shape)
        pivot = S[i, j]
        error = float(abs(pivot))
        cutoff = max(atol, rtol * oracle.scale,
                     8 * np.finfo(float).eps * oracle.scale)
        r = self.rank
        if error <= cutoff or (cap is not None and r >= cap):
            return error, None

        # Border the old LU without repivoting or recomputing existing factors.
        L = np.zeros((r + 1, r + 1), dtype=self.L.dtype)
        U = np.zeros_like(L)
        L[:r, :r], U[:r, :r] = self.L, self.U
        L[r, :r], L[r, r] = lower[i], 1
        U[:r, r], U[r, r] = upper[:, j], pivot
        self.L, self.U = L, U
        self.left.append(rows[i])
        self.right.append(cols[j])
        return error, (rows[i], cols[j], pivot.item())

    def core_left_interpolative(self, T):
        # T P^{-1} = (T U^{-1}) L^{-1}, via right triangular solves.
        A = self.right_U(T)
        return solve_triangular(
            self.L.T, A.T, lower=False, unit_diagonal=True
        ).T


def _random_indices(rng, shape, count):
    return [tuple(row) for row in rng.integers(
        0, np.asarray(shape), size=(count, len(shape))
    ).tolist()]


@dataclass(slots=True)
class _WorseningMonitor:
    """Constant-size state: significant-error reference and increase count."""
    patience: int
    rtol: float
    min_sweeps: int
    reference: float | None = None
    increases: int = 0

    def update(self, error, sweep, ready=True):
        if not ready or sweep < self.min_sweeps or not np.isfinite(error):
            self.reference, self.increases = None, 0
            return False
        if self.reference is None:
            self.reference = error
        elif error > self.reference*(1+self.rtol):
            self.reference = error
            self.increases += 1
        elif error < self.reference*(1-self.rtol):
            self.reference = error
            self.increases = 0
        # Ignore changes within the noise band without moving the reference:
        # several small increases can still accumulate into a real increase.
        return self.increases >= self.patience


def fit(oracle, shape, *, max_rank=32, max_sweeps=40, rtol=1e-10, atol=0.0,
        initial_pivot=None, initial_probes=64, validation_size=256,
        seed=0, dtype=None, I_vld=None, y_vld=None, e_vld=None,
        min_validation_rank=1, log=False, worsening_patience=None,
        worsening_rtol=0.01, worsening_min_sweeps=5):
    """Fit a real/complex TT from oracle(indices[m,d]) -> values[m].

    Shape need not be binary. initial_pivot, if given, must be an explicit
    nonzero entry; otherwise seed from the largest of initial_probes random
    entries plus the origin. Avoid weak seeds; pivots are never removed.
    dtype may be float64 or complex128 (inferred from the first oracle call).

    Full search queries only two-site blocks around the nested pivots.
    rtol is a local max-entry threshold relative to the largest sampled
    magnitude, not a global TT error bound. Validation points are drawn
    independently and are not used for pivoting; overlap by chance is
    possible. Sparse/disconnected support can go undiscovered.

    Supply I_vld, y_vld and e_vld for relative L2 validation stopping after
    each full forward/backward sweep (as in Teneva). y_vld may contain an
    independent reference, e.g. autodiff for a finite-difference oracle.
    min_validation_rank delays this stop until a warmup rank is reached;
    small boundary bonds are limited by their exact dimensional capacity.

    Set worsening_patience to a positive count to stop after that many
    successive significant validation-error increases. Increases/decreases
    exceeding worsening_rtol update the reference; decreases reset the count,
    and smaller changes are ignored. Monitoring starts after
    worsening_min_sweeps and the validation-rank warmup. None disables it.
    The stopping state contains only scalars; no earlier TT is saved or
    restored. The result always contains the last/current iterate, including
    when stop_reason is 'error_worsening'. Existing histories contain scalar
    errors, ranks and pivot records, never per-sweep TT snapshots.
    """
    shape = tuple(map(index, shape))
    d = len(shape)
    max_rank = None if max_rank is None else index(max_rank)
    max_sweeps = None if max_sweeps is None else index(max_sweeps)
    initial_probes, validation_size = map(
        index, (initial_probes, validation_size))
    if (not d or min(shape) <= 0
            or (max_rank is not None and max_rank < 1)
            or (max_sweeps is not None and max_sweeps < 1)):
        raise ValueError("use a positive shape and positive optional caps")
    if initial_probes < 0 or validation_size < 0:
        raise ValueError("sample counts must be nonnegative")
    if not np.isfinite(rtol) or not np.isfinite(atol) or min(rtol, atol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    if dtype is not None and np.dtype(dtype) not in (np.dtype("float64"),
                                                     np.dtype("complex128")):
        raise TypeError("dtype must be float64 or complex128")
    min_validation_rank = index(min_validation_rank)
    if (min_validation_rank < 1
            or (max_rank is not None and min_validation_rank > max_rank)):
        raise ValueError("min_validation_rank must be positive and within max_rank")
    supplied = (I_vld is not None, y_vld is not None, e_vld is not None)
    if any(supplied) and not all(supplied):
        raise ValueError("provide I_vld, y_vld and e_vld together")
    worsening_min_sweeps = index(worsening_min_sweeps)
    if (worsening_min_sweeps < 1 or not np.isfinite(worsening_rtol)
            or not 0 <= worsening_rtol < 1):
        raise ValueError('use positive worsening_min_sweeps and 0 <= worsening_rtol < 1')
    monitor = None
    if worsening_patience is not None:
        worsening_patience = index(worsening_patience)
        if worsening_patience < 1:
            raise ValueError('worsening_patience must be positive or None')
        if not all(supplied):
            raise ValueError('worsening stopping requires I_vld, y_vld and e_vld')
        monitor = _WorseningMonitor(worsening_patience,worsening_rtol,worsening_min_sweeps)
    if all(supplied):
        I_vld, y_vld = np.asarray(I_vld), np.asarray(y_vld)
        if (I_vld.ndim != 2 or I_vld.shape[1] != d or not len(I_vld)
                or I_vld.dtype.kind not in 'iu'
                or np.any(I_vld < 0) or np.any(I_vld >= np.asarray(shape))
                or y_vld.shape != (len(I_vld),) or not np.all(np.isfinite(y_vld))):
            raise ValueError("invalid validation indices or reference values")
        if not np.isfinite(e_vld) or e_vld < 0:
            raise ValueError("e_vld must be finite and nonnegative")
    f = _Oracle(oracle, dtype)
    fit_rng, val_rng = (np.random.default_rng(s) for s in
                        np.random.SeedSequence(seed).spawn(2))
    pivot_log, ranks = [], []
    last_error = None
    zero = False
    sweeps = 0
    validation_history = []

    def validation_error(cores):
        error = np.abs(evaluate(cores, I_vld) - y_vld)
        baseline = np.linalg.norm(y_vld)
        rel = float(np.linalg.norm(error) / baseline) if baseline else (
            float('inf') if np.any(error) else 0.0)
        return rel, float(np.max(error))
    left = (((),),) + ((),) * d
    right = ((),) * d + (((),),)

    if d == 1:
        cores = [f.values((i,) for i in range(shape[0])).reshape(1, -1, 1)]
        reason = "exact_vector"
    else:
        if initial_pivot is not None:
            p = tuple(map(index, initial_pivot))
            if len(p) != d or any(i < 0 or i >= n for i, n in zip(p, shape)):
                raise ValueError("initial_pivot is outside the tensor")
            start = f.values([p])[0]
            if start == 0:
                raise ValueError("initial_pivot must have a nonzero oracle value")
        else:
            q = [(0,) * d] + _random_indices(fit_rng, shape, initial_probes)
            y = f.values(q)
            i = int(np.argmax(np.abs(y)))
            p, start = q[i], y[i]

        if start == 0:
            zero = True
            reason = ("zero_tensor" if len(f.cache) == prod(shape)
                      else "zero_on_initial_probes")
            cores = [np.ones((1, n, 1), dtype=f.dtype) for n in shape]
            cores[0].fill(0)
        else:
            bonds = {k: _Bond(p[:k], p[k:], start, f.dtype) for k in range(1, d)}
            pivot_log.extend(Pivot(0, k, p[:k], p[k:], start.item()) for k in bonds)
            ranks.append((1,) * (d + 1))

            def prefixes(k):
                return bonds[k].left if k else [()]

            def suffixes(k):
                return bonds[k].right if k < d else [()]

            def build_cores():
                result = []
                for k, n in enumerate(shape):
                    rows = [p0 + (s,) for p0 in prefixes(k) for s in range(n)]
                    T = f.block(rows, suffixes(k + 1))
                    if k + 1 < d:
                        T = bonds[k + 1].core_left_interpolative(T)
                    result.append(T.reshape(len(prefixes(k)), n, len(suffixes(k + 1))))
                return result

            reason = "sweep_limit" if max_sweeps is not None else "not_converged"
            sweep = 0
            while max_sweeps is None or sweep < max_sweeps:
                sweep += 1
                sweeps = sweep
                any_added = False
                last_error = 0.0
                for order in (range(1, d), range(d - 1, 0, -1)):
                    for k in order:
                        rows = [p0 + (s,) for p0 in prefixes(k - 1)
                                for s in range(shape[k - 1])]
                        cols = [(s,) + q0 for s in range(shape[k])
                                for q0 in suffixes(k + 1)]
                        error, added = bonds[k].visit(f, rows, cols, max_rank, rtol, atol)
                        last_error = max(last_error, error)
                        if added is not None:
                            pivot_log.append(Pivot(sweep, k, *added))
                            any_added = True
                ranks.append((1, *(bonds[k].rank for k in range(1, d)), 1))
                if all(supplied):
                    cores = None  # Release the preceding TT before assembling the current one.
                    cores = build_cores()
                    rel, _ = validation_error(cores)
                    validation_history.append((sweep, rel))
                    if log:
                        print(f'PRRLU sweep={sweep} rank={max(ranks[-1])} '
                              f'e_vld={rel:.6e} target={e_vld:.6e}', flush=True)
                    ready = all(bonds[k].rank >= min(
                        min_validation_rank, prod(shape[:k]), prod(shape[k:]))
                        for k in range(1, d))
                    if ready and rel <= e_vld:
                        reason = 'e_vld'
                        break
                    if monitor is not None and monitor.update(rel,sweep,ready):
                        reason = 'error_worsening'
                        break
                if not any_added:
                    cutoff = max(atol, rtol * f.scale, 8 * np.finfo(float).eps * f.scale)
                    reason = "rank_cap" if last_error > cutoff else "local_tolerance"
                    break

            left = tuple(tuple(prefixes(k)) if k < d else () for k in range(d + 1))
            right = tuple(tuple(suffixes(k)) if k > 0 else () for k in range(d + 1))
            if not all(supplied):
                cores = build_cores()

    rel = mx = None
    if all(supplied):
        rel, mx = validation_error(cores)
        validation_size = len(I_vld)
    elif validation_size:
        probes = _random_indices(val_rng, shape, validation_size)
        truth = f.raw(probes)
        err = np.abs(evaluate(cores, probes) - truth)
        baseline = np.linalg.norm(truth)
        rel = float(np.linalg.norm(err) / baseline) if baseline else (
            float("inf") if np.any(err) else 0.0
        )
        mx = float(np.max(err))
    return Result(cores, left, right, tuple(pivot_log), tuple(ranks), len(f.cache),
                  validation_size, rel, mx, reason, zero, last_error,
                  sweeps, tuple(validation_history),
                  worsening_increases=monitor.increases if monitor is not None else 0)


