"""Measure fixed-rank packed storage on the final rounded velocity cores."""

from types import SimpleNamespace

import numpy as np
import torch

from metrics.turbulence.fixed_rank_packing import pack_core
from metrics.turbulence.sampled_divergence import morton_evaluator, tucker_evaluator
from src.qtt_interpolation.comb import get_R, get_roott, update_comb


def _pack_chain(cores):
    """Pack the bond to the left at each site and leave the first core dense."""
    packed = list(cores)
    for site in range(len(packed) - 1, 0, -1):
        packed[site], factor = pack_core(packed[site], outgoing_axis=0)
        packed[site - 1] = packed[site - 1] @ factor.T
    return packed


def _unpack_chain(cores):
    return [core if torch.is_tensor(core) else core.unpack() for core in cores]


def _measure_field(field, encoding, points):
    if encoding == 'interleaved':
        original_cores = field.cores
        ranks = field.R[1:-1]
        chain = _pack_chain(original_cores)
        restored = SimpleNamespace(cores=_unpack_chain(chain))
        packed_cores = chain
        restored_cores = restored.cores
        evaluator = morton_evaluator
    else:
        original_cores = [core for branch in field for core in branch]
        ranks = get_R(get_roott(field))[1:-1]
        ranks += [rank for branch in field for rank in get_R(branch)[1:-1]]
        branches = [_pack_chain(branch) for branch in field]
        trunk = _pack_chain(get_roott(branches))
        packed_cores = trunk + [core for branch in branches for core in branch[1:]]
        restored = [_unpack_chain(branch) for branch in branches]
        update_comb(restored, _unpack_chain(trunk))
        restored_cores = [core for branch in restored for core in branch]
        evaluator = tucker_evaluator

    if [core.shape for core in restored_cores] != [core.shape for core in original_cores]:
        raise RuntimeError('Unpacking changed the shape of a core.')

    dense_entries = sum(core.numel() for core in original_cores)
    packed_entries = sum(
        core.numel() if torch.is_tensor(core) else core.stored_entries for core in packed_cores
    )
    expected_entries = dense_entries - sum(rank**2 for rank in ranks)
    if packed_entries != expected_entries:
        raise RuntimeError(f'Expected {expected_entries} packed entries, found {packed_entries}.')

    pivot_count = sum(core.pivot_index_count for core in packed_cores if not torch.is_tensor(core))

    # Small batches keep point evaluation bounded on high-rank Morton chains.
    evaluate_before = evaluator(field)
    evaluate_after = evaluator(restored)
    squared_error = 0.0
    squared_norm = 0.0
    max_error = 0.0
    for start in range(0, len(points), 64):
        batch = points[start:start + 64]
        values = evaluate_before(batch)
        error = evaluate_after(batch) - values
        squared_error += float(error @ error)
        squared_norm += float(values @ values)
        max_error = max(max_error, float(np.max(np.abs(error))))

    if not np.isfinite(squared_error) or not np.isfinite(squared_norm):
        raise RuntimeError('Packed storage validation produced nonfinite values.')
    relative_error = np.sqrt(squared_error / squared_norm) if squared_norm else 0.0
    if relative_error > 1e-9 or (squared_norm == 0.0 and max_error > 0.0):
        raise RuntimeError(f'Packed storage validation failed: relative error {relative_error:.3e}.')

    return {
        'dense_float_entries': dense_entries,
        'packed_float_entries': packed_entries,
        'pivot_index_count': pivot_count,
        'relative_sample_error': relative_error,
        'max_absolute_sample_error': max_error,
    }


def gauge_storage(fields, encoding, n, samples, seed):
    """Return measured payload sizes and sample errors for all three components."""
    points = np.random.default_rng(seed).integers(0, n, size=(samples, 3))
    components = [_measure_field(field, encoding, points) for field in fields]
    return {
        'format': 'fixed-rank identity pivot blocks',
        'sample_count': samples,
        'sample_seed': seed,
        'components': components,
    }
