# %%
from pathlib import Path
import sys
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # two up
sys.path.insert(0, str(BASE_DIR))
from src.qtt_interpolation.utils import *
from src.qtt_interpolation.int_tools import *
from src.qtt_interpolation.comb import *
from metrics.mutils import *
import teneva as ten
import numpy as np
from time import perf_counter as time
import json
import os
import fcntl
import gc

# %% Data preparation
# prepare output directory & JSONL file

RUN_GROUP = os.environ.get('QTT_RUN_GROUP', 'all')
if RUN_GROUP not in ('all', 'maxvol', 'prrlu', 'tti'):
    raise ValueError('QTT_RUN_GROUP must be all, maxvol, prrlu, or tti')
RUN_TTI = RUN_GROUP in ('all', 'tti')
RUN_CROSS = RUN_GROUP != 'tti'
CROSS_BACKEND = {'maxvol': 'teneva', 'prrlu': 'prrlu', 'tti': 'tti'}.get(
    RUN_GROUP, os.environ.get('QTT_CROSS_BACKEND', 'teneva'))
if RUN_CROSS and CROSS_BACKEND not in ('teneva', 'prrlu'):
    raise ValueError('QTT_CROSS_BACKEND must be teneva or prrlu')
CROSS_DERIVATIVE_ORACLE = os.environ.get('QTT_CROSS_DERIVATIVE_ORACLE', 'richardson')
if CROSS_DERIVATIVE_ORACLE not in ('richardson', 'autodiff'):
    raise ValueError('QTT_CROSS_DERIVATIVE_ORACLE must be richardson or autodiff')
default_tag = 'prrlu_r5' if CROSS_BACKEND == 'prrlu' else 'r5'
if CROSS_DERIVATIVE_ORACLE == 'autodiff':
    default_tag += '_autodiff'
EXPERIMENT_TAG = os.environ.get('QTT_EXPERIMENT_TAG', default_tag)
EXPERIMENT_FAMILY = os.environ.get('QTT_EXPERIMENT_FAMILY', 'reset_v8_split')
REFERENCE_BASELINE = os.environ.get('QTT_REFERENCE_BASELINE')
jsonl_path = (BASE_DIR / "metrics" / "data" / "masks" /
              f"1d_function_ed_vld_{EXPERIMENT_TAG}.jsonl")


# %% Configuration

def mean_std(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1:
        return x.item(), 0.0
    return x.mean(), x.std(ddof=1)  # sample std


def f_h3_d(x, h=1e-4):
    """Black-box first derivative using Richardson extrapolation."""
    x = tn.as_tensor(x, dtype=tn.float64)
    at_boundary = (x < h) | (x > 1.0 - h)

    def estimate(step):
        centered = (f_h3(x + step) - f_h3(x - step)) / (2.0*step)
        forward = (-3.0*f_h3(x) + 4.0*f_h3(x + step)
                   - f_h3(x + 2.0*step)) / (2.0*step)
        backward = (3.0*f_h3(x) - 4.0*f_h3(x - step)
                    + f_h3(x - 2.0*step)) / (2.0*step)
        return tn.where(x < h, forward,
                        tn.where(x > 1.0 - h, backward, centered))

    d_h = estimate(h)
    d_h2 = estimate(h/2.0)
    d_h4 = estimate(h/4.0)
    richardson_h = (4.0*d_h2 - d_h) / 3.0
    richardson_h2 = (4.0*d_h4 - d_h2) / 3.0
    interior = (16.0*richardson_h2 - richardson_h) / 15.0
    boundary = (8.0*richardson_h2 - richardson_h) / 7.0
    return tn.where(at_boundary, boundary, interior)


def f_h3_dd(x, h=3e-4):
    """Black-box second derivative using Richardson extrapolation."""
    x = tn.as_tensor(x, dtype=tn.float64)
    at_boundary = (x < h) | (x > 1.0 - h)

    def estimate(step):
        centered = (f_h3(x + step) - 2.0*f_h3(x)
                    + f_h3(x - step)) / step**2
        forward = (2.0*f_h3(x) - 5.0*f_h3(x + step)
                   + 4.0*f_h3(x + 2.0*step)
                   - f_h3(x + 3.0*step)) / step**2
        backward = (2.0*f_h3(x) - 5.0*f_h3(x - step)
                    + 4.0*f_h3(x - 2.0*step)
                    - f_h3(x - 3.0*step)) / step**2
        return tn.where(x < h, forward,
                        tn.where(x > 1.0 - h, backward, centered))

    dd_h = estimate(h)
    dd_h2 = estimate(h/2.0)
    dd_h4 = estimate(h/4.0)
    richardson_h = (4.0*dd_h2 - dd_h) / 3.0
    richardson_h2 = (4.0*dd_h4 - dd_h2) / 3.0
    interior = (16.0*richardson_h2 - richardson_h) / 15.0
    boundary = (8.0*richardson_h2 - richardson_h) / 7.0
    return tn.where(at_boundary, boundary, interior)


def f_h3_exact_samples(x, derivative):
    """Return function samples and derivatives up to the requested order."""
    if derivative == 0:
        return (f_h3(x).detach(),)
    with tn.enable_grad():
        x = x.detach().requires_grad_(True)
        values = f_h3(x)
        first, = tn.autograd.grad(
            values, x, grad_outputs=tn.ones_like(values),
            create_graph=derivative == 2)
        samples = (values.detach(), first.detach())
        if derivative == 2:
            second, = tn.autograd.grad(first, x, grad_outputs=tn.ones_like(first))
            samples += (second.detach(),)
    return samples


def ften3d(I, a, b, derivative=0):
    X = ind_to_r_g(I,a=a,b=b,d=1,pdp=1)
    x = X[:,0]
    x = tn.tensor(x, dtype=tn.float64)
    functions = {0: f_h3, 1: f_h3_d, 2: f_h3_dd}
    if derivative not in functions:
        raise ValueError("derivative must be 0, 1, or 2")
    if derivative and CROSS_DERIVATIVE_ORACLE == 'autodiff':
        return f_h3_exact_samples(x, derivative)[derivative].numpy()
    return functions[derivative](x).numpy()


fu = lambda I: ften3d(I, a=[0], b=[1], derivative=0)
fud = lambda I: ften3d(I, a=[0], b=[1], derivative=1)
fudd = lambda I: ften3d(I, a=[0], b=[1], derivative=2)

#%% parameters------------------
tn.set_default_dtype(tn.float64)

p_coarse = int(os.environ.get('QTT_P_COARSE', '18'))
p_final = int(os.environ.get('QTT_P_FINAL', '28'))
target_levels = tuple(int(p) for p in os.environ.get(
    'QTT_TARGET_LEVELS', ','.join(map(str,range(p_coarse+1,p_final+1)))).split(','))
if (not target_levels or len(set(target_levels)) != len(target_levels)
        or any(p <= p_coarse or p > p_final for p in target_levels)):
    raise ValueError('QTT_TARGET_LEVELS must contain distinct levels between coarse+1 and final')
reps = int(os.environ.get('QTT_REPS', '10'))
rep_start = int(os.environ.get('QTT_REP_START', '1'))
if reps < 1 or rep_start < 1:
    raise ValueError('QTT_REPS and QTT_REP_START must be positive integers')
n_e = int(os.environ.get('QTT_ERROR_REPS', '10'))
Nsamples = int(os.environ.get('QTT_SAMPLES', str(2**16)))
Nvalidation = int(os.environ.get('QTT_VALIDATION_SIZE', str(2**12)))
ERROR_METRIC = os.environ.get('QTT_ERROR_METRIC', 'tt_weighted_mc')
if ERROR_METRIC not in ('tt_weighted_mc', 'full_rmse'):
    raise ValueError('QTT_ERROR_METRIC must be tt_weighted_mc or full_rmse')
FULL_RMSE_BATCH = int(os.environ.get('QTT_FULL_RMSE_BATCH', str(2**18)))
UNLIMITED_SWEEPS = os.environ.get('QTT_UNLIMITED_SWEEPS', '0') == '1'
SWEEP_CAP = None if UNLIMITED_SWEEPS else int(
    os.environ.get('QTT_MAX_SWEEPS', '40'))
WORSENING_PATIENCE = int(os.environ.get('QTT_WORSENING_PATIENCE','0'))
WORSENING_RTOL = float(os.environ.get('QTT_WORSENING_RTOL','0.01'))
WORSENING_MIN_SWEEPS = int(os.environ.get('QTT_WORSENING_MIN_SWEEPS','5'))
if WORSENING_PATIENCE < 0:
    raise ValueError('QTT_WORSENING_PATIENCE must be nonnegative (zero disables the rule)')
VALIDATION_ORDER_ONLY = os.environ.get(
    'QTT_VALIDATION_ORDER_ONLY', '0') == '1'
if VALIDATION_ORDER_ONLY:
    raise ValueError('The reset benchmark requires exact validation targets')
BUDGET_PROFILE = os.environ.get('QTT_BUDGET_PROFILE',
                                'shared' if RUN_GROUP == 'tti' else 'hard')
if RUN_GROUP == 'tti' and BUDGET_PROFILE != 'shared':
    raise ValueError('TTI-only runs require QTT_BUDGET_PROFILE=shared')

DERIVATIVE_PREFIXES = ('', 'd ', 'dd ')
active_derivatives = tuple(int(d) for d in os.environ.get('QTT_DERIVATIVES','0,1,2').split(','))
if (not active_derivatives or len(set(active_derivatives)) != len(active_derivatives)
        or any(d not in (0,1,2) for d in active_derivatives)):
    raise ValueError('QTT_DERIVATIVES must select distinct orders from 0,1,2')
if RUN_TTI and set(active_derivatives) != {0,1,2}:
    raise ValueError('Derivative selection is supported for cross-only runs')
TTI_KERNELS = {
    'keys': {
        'label': 'TTI Keys', 'name': 'Keys C1 cubic (a=-1/2)',
        'boundary': 'quadratic', 'coarse_group': 'four_tap_quadratic',
    },
    'bspline': {
        'label': 'TTI B3', 'name': 'unfiltered cubic B3 (four tap)',
        'boundary': 'quadratic', 'coarse_group': 'four_tap_quadratic',
    },
    'six_tap': {
        'label': 'TTI K', 'name': 'compact cubic K on (-3,3) (six tap)',
        'boundary': 'cubic', 'coarse_group': 'six_tap_cubic',
    },
}
METHOD_DERIVATIVES = {
    prefix + method: derivative
    for derivative, prefix in enumerate(DERIVATIVE_PREFIXES)
    for method in ('cross', *(item['label'] for item in TTI_KERNELS.values()))
}
ALL_METHOD_NAMES = tuple(METHOD_DERIVATIVES)
METHOD_NAMES = tuple(method for method in ALL_METHOD_NAMES
                     if METHOD_DERIVATIVES[method] in active_derivatives
                     and ((method.endswith('cross') and RUN_CROSS)
                          or (not method.endswith('cross') and RUN_TTI)))
METHOD_INDICES = {method: i for i, method in enumerate(ALL_METHOD_NAMES)}
default_budgets = {'hard': ('1e-13', '1e-7', '1e-4'),
                   'loose': ('1e-12', '1e-6', '1e-3')}
if BUDGET_PROFILE not in default_budgets and not (
        RUN_GROUP == 'tti' and BUDGET_PROFILE == 'shared'):
    raise ValueError('QTT_BUDGET_PROFILE must be hard or loose')
budgets = tuple(float(os.environ.get(name, default)) for name, default in zip(
    ('QTT_BUDGET_F', 'QTT_BUDGET_D', 'QTT_BUDGET_DD'),
    default_budgets.get(BUDGET_PROFILE, default_budgets['hard'])))
PROFILE_BUDGETS = {profile: tuple(map(float, values))
                   for profile, values in default_budgets.items()}
if BUDGET_PROFILE in PROFILE_BUDGETS:
    PROFILE_BUDGETS[BUDGET_PROFILE] = budgets
ACCURACY_BUDGETS = {
    method: budgets[derivative]
    for method, derivative in METHOD_DERIVATIVES.items()
}
TTI_CONFIG = {
    prefix + config['label']: {
        'tti_kernel': config['name'],
        'tti_kernel_id': kernel,
        'tti_boundary': config['boundary'],
        'tti_coarse_group': config['coarse_group'],
        'derivative_order': derivative,
    }
    for derivative, prefix in enumerate(DERIVATIVE_PREFIXES)
    for kernel, config in TTI_KERNELS.items()
}


def make_validation_data(p, rep):
    """Independent dyadic validation indices and autodiff references."""
    rng = np.random.default_rng(10_000*rep + p)
    indices = rng.integers(0, 2, size=(Nvalidation, p), dtype=np.int64)
    points = ind_to_r_g(indices, a=[0], b=[1], d=1, pdp=1)[:, 0]
    x = tn.tensor(points, dtype=tn.float64)
    samples = f_h3_exact_samples(x, max(active_derivatives))
    references = {prefix + 'cross': sample.numpy()
                  for prefix, sample in zip(DERIVATIVE_PREFIXES, samples)}
    return indices, references


def relative_validation_target(values, absolute_budget):
    """Convert an absolute RMSE budget to Teneva's relative L2 target."""
    reference_rms = float(np.sqrt(np.mean(np.asarray(values, dtype=float)**2)))
    raw_target = absolute_budget / reference_rms
    target = raw_target
    if VALIDATION_ORDER_ONLY:
        # Accept any relative error in the requested decimal decade.  For
        # example, a raw target of 1.97e-11 becomes the exclusive-decade
        # boundary 1e-10, so values such as 4e-11 are accepted.
        target = 10.0**np.ceil(np.log10(raw_target))
    return target, raw_target, reference_rms


def exact_reference_batch(p, start, stop, derivative):
    """Evaluate the exact field or derivative on a contiguous dyadic block."""
    x = tn.arange(start, stop, dtype=tn.float64) / (2**p)
    return f_h3_exact_samples(x, derivative)[derivative]


def as_torchtt(value):
    """Convert Teneva/prrLU cores to torchtt without additional rounding."""
    if isinstance(value, tntt.TT):
        return value
    return tntt.TT([
        tn.as_tensor(core, dtype=tn.float64) for core in value
    ])


def full_uniform_errors(p, derivative, approximations):
    """Exact uniform RMSE and Linf for TT approximations on all 2**p points."""
    total = 2**p
    print(f'dense full RMSE p={p}, derivative={derivative}: '
          f'{", ".join(approximations)} over {total:,} points', flush=True)
    labels = tuple(approximations)
    dense = {
        label: as_torchtt(value).full().reshape(-1)
        for label, value in approximations.items()
    }
    squared_errors = {label: 0.0 for label in labels}
    max_errors = {label: 0.0 for label in labels}
    for start in range(0, total, FULL_RMSE_BATCH):
        stop = min(start + FULL_RMSE_BATCH, total)
        reference = exact_reference_batch(p, start, stop, derivative)
        for label, approximation in dense.items():
            residual = approximation[start:stop] - reference
            squared_errors[label] += float(tn.dot(residual, residual))
            max_errors[label] = max(
                max_errors[label], float(tn.max(tn.abs(residual))))
    results = {
        label: (np.sqrt(squared_errors[label] / total), max_errors[label])
        for label in labels
    }
    del dense
    gc.collect()
    return results


def sampled_tt_error(approximation, p, derivative, sample_count, seed):
    """TT-amplitude-weighted Monte Carlo RMSE for one approximation."""
    tensor = as_torchtt(approximation)
    generator = tn.Generator(device=tensor.cores[0].device).manual_seed(seed)
    samples = tt_mc_sample(tensor.cores, sample_count, rng=generator)
    estimated = tensor.apply_mask(samples.T)
    weights = np.asarray([2.0**(-i-1) for i in range(p)])
    points = tn.as_tensor(
        (weights @ samples.detach().cpu().numpy()).T, dtype=tn.float64)
    reference = f_h3_exact_samples(points, derivative)[derivative]
    return float(tn.linalg.vector_norm(estimated-reference) / np.sqrt(sample_count))


def run_cross(oracle, initial, *, seed, **kwargs):
    """Use the same held-out relative target and sweep cap for either backend."""
    if CROSS_BACKEND == 'teneva':
        return ten.cross(oracle, initial, **kwargs)
    from metrics.masks.prrlu_ttcross import fit
    started = time()
    sweep_cap = kwargs['nswp']
    result = fit(
        oracle, [core.shape[1] for core in initial], dtype=np.float64,
        max_sweeps=sweep_cap,
        max_rank=None if sweep_cap is None else 1 + 2*sweep_cap,
        rtol=0.0, atol=0.0, seed=seed, min_validation_rank=5,
        I_vld=kwargs['I_vld'], y_vld=kwargs['y_vld'], e_vld=kwargs['e_vld'],
        validation_size=0, log=kwargs['log'],
        worsening_patience=WORSENING_PATIENCE or None,
        worsening_rtol=WORSENING_RTOL,worsening_min_sweeps=WORSENING_MIN_SWEEPS)
    if any(core.dtype != np.float64 for core in result.cores):
        raise TypeError('PRRLU benchmark requires float64 cores')
    kwargs['info'].update(
        t=time()-started, e_vld=result.relative_validation_error,
        stop=result.stop_reason, nswp=result.sweeps,
        fit_queries=result.unique_fit_queries,
        validation_history=result.validation_history, core_dtype='float64',
        worsening_increases=result.worsening_increases,
        returned_iterate=result.returned_iterate)
    return result.cores


def load_completed_records(path):
    """Return checkpoint keys already present in the JSONL output."""
    completed = set()
    if not path.exists():
        return completed
    with path.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f'Ignoring incomplete checkpoint line {line_number}', flush=True)
                continue
            if row.get('method') in ('d cross', 'dd cross'):
                saved_oracle = row.get('cross_derivative_oracle', 'richardson')
                if saved_oracle != CROSS_DERIVATIVE_ORACLE:
                    raise ValueError(
                        f'{path}:{line_number} uses the {saved_oracle} derivative oracle. '
                        f'Set a new QTT_EXPERIMENT_TAG for {CROSS_DERIVATIVE_ORACLE}.')
            if all(key in row for key in ('rep', 'scale', 'method')):
                completed.add((int(row['rep']), int(row['scale']), row['method']))
    return completed


def append_checkpoint(path, row):
    """Append and fsync one result so completed work survives abrupt job failure."""
    safe_row = {}
    for key, value in row.items():
        if isinstance(value, tn.Tensor):
            safe_row[key] = value.item() if value.numel() == 1 else value.tolist()
        elif isinstance(value, np.generic):
            safe_row[key] = value.item()
        else:
            safe_row[key] = value
    with path.open('a') as stream:
        # Multiple Slurm batches append distinct repetition ranges to the same
        # JSONL. Lock each complete line so concurrent writers cannot interleave.
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.write(json.dumps(safe_row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def build_tti_coarse(values, boundary_value):
    """One dense TT-SVD, then shared MPO shifts and labeled coarse rounds."""
    started = time()
    coarse = tntt.TT(values, [2]*p_coarse, eps=1e-14)
    svd_time = time() - started
    cache, shared, timings = {}, {}, {}
    for kernel, config in TTI_KERNELS.items():
        group = config['coarse_group']
        if group not in cache:
            started = time()
            shifted = qtt_I_1D_prepare(
                coarse, p_coarse+1, boundary_value,
                kernel=kernel, boundary=config['boundary'])
            shifts_time = time() - started
            started = time()
            prepared = qtt_I_1D_round_coarse(shifted, eps=1e-14)
            round_time = time() - started
            cache[group] = (prepared, shifts_time, round_time)
        prepared, shifts_time, round_time = cache[group]
        shared[kernel] = dict(prepared, kernel=kernel)
        timings[kernel] = {
            'coarse_ttsvd_time': svd_time,
            'mpo_shifts_time': shifts_time,
            'coarse_round_time': round_time,
            'coarse_group': group,
        }
    return shared, timings


def build_tti_fine(shared, coarse_timings, p):
    """Round each labeled polynomial block, then contract; no output round."""
    outputs, method_times, timings = {}, {}, {}
    for kernel, config in TTI_KERNELS.items():
        prepared = dict(shared[kernel], nc=p-p_coarse, fscale=p)
        kernel_times = dict(coarse_timings[kernel])
        fine_by_derivative = {}
        for derivative, prefix in enumerate(DERIVATIVE_PREFIXES):
            started = time()
            tails = qtt_I_1D_polynomial_tails(
                prepared, p_derivative=derivative, eps=1e-14)
            polynomial_time = time() - started
            started = time()
            output = qtt_I_1D_from_prepared(
                prepared, p_derivative=derivative, eps=1e-14,
                polynomial_tails=tails)
            if derivative:
                output = ((2**p_coarse)**derivative) * output
            contraction_time = time() - started
            fine_time = polynomial_time + contraction_time
            method = prefix + config['label']
            outputs[method] = output
            fine_by_derivative[str(derivative)] = {
                'polynomial_round_time': polynomial_time,
                'label_contraction_time': contraction_time,
                'fine_time': fine_time,
            }
            method_times[method] = sum(kernel_times[field] for field in (
                'coarse_ttsvd_time', 'mpo_shifts_time', 'coarse_round_time')) + fine_time
        for field in ('polynomial_round_time', 'label_contraction_time', 'fine_time'):
            kernel_times[field] = sum(
                item[field] for item in fine_by_derivative.values())
        kernel_times['total_time'] = sum(kernel_times[field] for field in (
            'coarse_ttsvd_time', 'mpo_shifts_time', 'coarse_round_time', 'fine_time'))
        kernel_times['fine_by_derivative'] = fine_by_derivative
        timings[kernel] = kernel_times
    return outputs, method_times, timings


jsonl_path.parent.mkdir(parents=True, exist_ok=True)
jsonl_path.touch(exist_ok=True)
completed_records = load_completed_records(jsonl_path)
if completed_records:
    print(f'Resuming with {len(completed_records)} rows already checkpointed', flush=True)

# Function evaluation is outside the construction timer, as in the old runs.
if RUN_TTI:
    x0 = tn.arange(2**p_coarse, dtype=tn.float64) / 2**p_coarse
    y0 = f_h3(x0).detach()
    boundary_value = f_h3(tn.tensor(1.0, dtype=tn.float64)).detach()

for rep in range(rep_start, rep_start + reps):
    pending_scales = [p for p in target_levels
                      if not {(rep, p, method) for method in METHOD_NAMES}.issubset(
                          completed_records)]
    if not pending_scales:
        continue
    # Independent timing per repetition: exactly one coarse TT-SVD, reused by
    # all kernels, derivatives, and target levels within this repetition.
    if RUN_TTI:
        shared_coarse, coarse_timings = build_tti_coarse(y0, boundary_value)
    for p in pending_scales:
        print(f'repetition {rep}, dimension {p}', flush=True)
        tti_values, tti_times, tti_timings = {}, {}, {}
        if RUN_TTI:
            tti_values, tti_times, tti_timings = build_tti_fine(
                shared_coarse, coarse_timings, p)

        validation_targets = {}
        raw_validation_targets = {}
        reference_rms = {}
        cross_info, cross_values = {}, {}
        if RUN_CROSS:
            I_vld, y_vld = make_validation_data(p, rep)
        for derivative, oracle in (enumerate((fu, fud, fudd)) if RUN_CROSS else ()):
            if derivative not in active_derivatives:
                continue
            method = DERIVATIVE_PREFIXES[derivative] + 'cross'
            (validation_targets[method], raw_validation_targets[method],
             reference_rms[method]) = relative_validation_target(
                 y_vld[method], ACCURACY_BUDGETS[method])
            seed = 100_000*rep + 10*p + derivative
            np.random.seed(seed)
            initial = ten.rand([2]*p, 5, seed=seed)
            info = {}
            cross_values[method] = run_cross(
                oracle, initial, seed=seed, m=None, e=None, nswp=SWEEP_CAP,
                dr_min=1, dr_max=2, log=True, cache=None, m_cache_scale=5,
                info=info, I_vld=I_vld, y_vld=y_vld[method],
                e_vld=validation_targets[method])
            cross_info[method] = info
            info['initial_seed'] = seed

        approximations = {**cross_values, **tti_values}
        sampled_errors = {method: [] for method in METHOD_NAMES}
        error_repetitions = n_e if ERROR_METRIC == 'tt_weighted_mc' else 0
        if error_repetitions:
            print('doing TT-weighted samples',flush=True)
        for e in range(error_repetitions):
            for method in METHOD_NAMES:
                method_index = METHOD_INDICES[method]
                sample_seed = 10_000_000*rep + 10_000*p + 100*e + method_index
                sampled_errors[method].append(sampled_tt_error(
                    approximations[method], p,
                    METHOD_DERIVATIVES[method], Nsamples, sample_seed))

        error_values = {}
        standard_errors = {}
        for method in METHOD_NAMES:
            error_values[method], standard_errors[method] = mean_std(
                sampled_errors[method])

        full_linf = {method: np.nan for method in METHOD_NAMES}
        if ERROR_METRIC == 'full_rmse':
            grouped_methods = {
                derivative: tuple(method for method in METHOD_NAMES
                                  if METHOD_DERIVATIVES[method] == derivative)
                for derivative in range(3)
            }
            for derivative, methods in grouped_methods.items():
                if not methods:
                    continue
                results = full_uniform_errors(
                    p, derivative,
                    {method: approximations[method] for method in methods})
                for method in methods:
                    error_values[method], full_linf[method] = results[method]
                    standard_errors[method] = 0.0
        

        construction_times = {
            **{method: info['t'] for method, info in cross_info.items()},
            **tti_times,
        }
        bond_ranks = {
            method: [int(rank) for rank in
                     (value.R if isinstance(value, tntt.TT) else get_R(value))]
            for method, value in approximations.items()
        }
        compressions = {
            method: tt_comp(value) for method, value in approximations.items()
        }

        # Save each method as an independent, crash-safe checkpoint.
        for method in METHOD_NAMES:
            checkpoint_key = (rep, p, method)
            if checkpoint_key in completed_records:
                continue
            raw_row = {
            'benchmark_version': 'tti_budget_reset_v8_split',
            'experiment': EXPERIMENT_TAG,
            'experiment_family': EXPERIMENT_FAMILY,
            'reference_baseline': REFERENCE_BASELINE,
            'run_group': RUN_GROUP,
            'computed_derivatives':list(active_derivatives),
            'cross_backend': CROSS_BACKEND,
            'budget_profile': BUDGET_PROFILE,
            'rep':    rep,
            'method': method,
            'scale': p,
            'accuracy_budget': (None if BUDGET_PROFILE == 'shared'
                                else ACCURACY_BUDGETS[method]),
            'accuracy_met': (None if BUDGET_PROFILE == 'shared' else
                             error_values[method] <= ACCURACY_BUDGETS[method]),
            'accuracy_budget_by_profile': {
                profile: float(values[METHOD_DERIVATIVES[method]])
                for profile, values in PROFILE_BUDGETS.items()},
            'accuracy_met_by_profile': {
                profile: bool(error_values[method] <=
                              float(values[METHOD_DERIVATIVES[method]]))
                for profile, values in PROFILE_BUDGETS.items()},
            'error': error_values[method],
            'serror': standard_errors[method],
            'error_metric': ('uniform_full_rmse' if ERROR_METRIC == 'full_rmse'
                             else 'tt_amplitude_weighted_mc_rmse'),
            'error_points': 2**p if ERROR_METRIC == 'full_rmse' else Nsamples*n_e,
            'sweep_policy': ('not_applicable' if not RUN_CROSS else
                             'validation_only' if UNLIMITED_SWEEPS else 'capped'),
            'sweep_cap': SWEEP_CAP if RUN_CROSS else None,
            'time': construction_times[method],
            'rmax': max(bond_ranks[method]),
            'ranks': bond_ranks[method],
            'erank': compressions[method],
            'three_cross_total_time': (
                sum(info['t'] for info in cross_info.values())
                if {'cross','d cross','dd cross'}.issubset(cross_info) else None),
            'tti_timings': tti_timings,
            'coarse_ttsvd_count_per_rep': 1 if RUN_TTI else 0,
            'coarse_round_count_per_rep': 2 if RUN_TTI else 0,
            'fine_round_count_per_kernel_per_scale': 3 if RUN_TTI else 0,
            'final_global_round_count': 0,
            'coarse_setup_reused_across_scales': RUN_TTI,
            'coarse_timing_rep': rep,
            'construction_time_includes_function_sampling': method.endswith('cross'),
            'sample_seed_policy': '10000000*rep+10000*scale+100*error_rep+method_index',
            'total_time_definition': (
                'three_cross=sum(f,f_prime,f_double_prime); '
                'per_kernel=one_shared_coarse_ttsvd+MPO_shifts_and_boundaries+'
                'one_labeled_coarse_round+three_labeled_polynomial_rounds+'
                'label_contractions; Keys_and_B3_share_coarse; no_final_round'),
            }
            if method in TTI_CONFIG:
                raw_row.update(TTI_CONFIG[method])
                raw_row['tti_rank_correction'] = 'shared_labeled_MPO_coarse_block'
                if method == 'dd TTI Keys':
                    raw_row['knot_derivative_convention'] = 'right_cell'
            if ERROR_METRIC == 'full_rmse':
                raw_row['linf_error'] = full_linf[method]
            if method in cross_info:
                if method in ('d cross', 'dd cross'):
                    raw_row['cross_derivative_oracle'] = CROSS_DERIVATIVE_ORACLE
                info = cross_info[method]
                stop_reason = info['stop']
                if stop_reason == 'e_vld':
                    convergence_status = 'validation_target_reached'
                    convergence_limit_label = (
                        f"e_vld<={validation_targets[method]:.6e}")
                elif stop_reason in ('sweep_limit', 'nswp'):
                    convergence_status = 'sweep_cap_reached'
                    convergence_limit_label = f'max_sweeps={SWEEP_CAP}'
                elif stop_reason == 'rank_cap':
                    convergence_status = 'rank_cap_reached'
                    convergence_limit_label = 'rank_cap_reached'
                elif stop_reason == 'error_worsening':
                    convergence_status = 'validation_error_worsening'
                    convergence_limit_label = (
                        f'{WORSENING_PATIENCE}_successive_increases_over_{WORSENING_RTOL:g}')
                else:
                    convergence_status = f'{stop_reason}_reached'
                    convergence_limit_label = stop_reason
                raw_row.update({
                    'cross_initial_seed': info['initial_seed'],
                    'validation_size': Nvalidation,
                    'validation_relative_target': validation_targets[method],
                    'validation_relative_target_raw': raw_validation_targets[method],
                    'validation_target_policy': ('decimal_order'
                                                 if VALIDATION_ORDER_ONLY
                                                 else 'exact'),
                    'validation_relative_error': info['e_vld'],
                    'validation_rmse': info['e_vld'] * reference_rms[method],
                    'cross_stop': stop_reason,
                    'cross_sweeps': info['nswp'],
                    'convergence_status': convergence_status,
                    'convergence_limit_label': convergence_limit_label,
                    'validation_target_reached': stop_reason == 'e_vld',
                    'sweep_limit_reached': stop_reason in ('sweep_limit', 'nswp'),
                })
                if CROSS_BACKEND == 'prrlu':
                    raw_row.update({key: info[key] for key in (
                        'fit_queries', 'validation_history', 'core_dtype',
                        'worsening_increases','returned_iterate')})
                    raw_row.update(worsening_patience=WORSENING_PATIENCE,
                                   worsening_rtol=WORSENING_RTOL,
                                   worsening_min_sweeps=WORSENING_MIN_SWEEPS)
            else:
                raw_row.update({
                    'convergence_status': 'not_applicable',
                    'convergence_limit_label': 'not_applicable_tti',
                    'validation_target_reached': None,
                    'sweep_limit_reached': None,
                })
            append_checkpoint(jsonl_path, raw_row)
            completed_records.add(checkpoint_key)
            

        print(f"  rep {rep}/{rep_start + reps - 1} saved", end='\r', flush=True)
    
