"""Split labeled cubic interpolation for 3D QTT representations."""

from functools import lru_cache

import numpy as np
import torch as tn
import torchtt as tntt
from torchtt._decomposition import SVD, rank_chop

from .int_tools import (
    qtt_I_1D_from_prepared,
    qtt_I_1D_polynomial_tails,
    qtt_I_1D_round_coarse,
)
from .utils import P_qtt, zukron3


def morton_tt_svd(codes, values, power, eps=1e-12):
    """Compute TT-SVD without materializing zero or repeated Morton columns.

    Each suffix is identified by its pair of columns at the previous split.
    Identical pairs have identical numerical columns. Scaling one copy by the
    square root of its multiplicity preserves the singular values and left
    singular vectors of the unfolding. The scale is removed before the next
    split, which continues to store only one copy of each column.
    """
    modes = 3 * power
    if not len(codes):
        return tntt.zeros([2] * modes, dtype=values.dtype)

    values = values.reshape(-1)
    if tn.equal(values, values[0].expand_as(values)):
        distinct = values[:1]
        pattern_ids = np.ones(len(codes), dtype=np.int64)
    else:
        distinct, pattern_ids = np.unique(values.numpy(), return_inverse=True)
        distinct = tn.as_tensor(distinct, dtype=values.dtype)
        pattern_ids += 1

    # Pattern zero represents a missing, identically zero suffix.
    factor = tn.cat((values.new_zeros(1), distinct)).reshape(1, -1)
    tolerance = eps / np.sqrt(modes - 1)
    cores = []
    for shift in range(modes - 1, 0, -1):
        digit = codes >> shift
        codes, columns = np.unique(codes & ((1 << shift) - 1), return_inverse=True)
        pairs = np.zeros((2, len(codes)), dtype=np.int64)
        pairs[digit, columns] = pattern_ids
        width = factor.shape[1]
        keys, pattern_ids, counts = np.unique(
            pairs[0] * width + pairs[1], return_inverse=True, return_counts=True)
        pattern_ids += 1
        pair_ids = np.stack(np.divmod(keys, width))

        left_rank = factor.shape[0]
        unfolding = factor[:, pair_ids].reshape(2 * left_rank, -1)
        weights = None
        if len(keys) < len(codes):
            weights = tn.as_tensor(np.sqrt(counts), dtype=values.dtype)
            unfolding *= weights
        u, singular, v = SVD(unfolding)
        rank = rank_chop(singular.numpy(), tolerance * tn.linalg.vector_norm(singular).item())
        cores.append(u[:, :rank].reshape(left_rank, 2, rank).contiguous())
        right = singular[:rank, None] * v[:rank]
        if weights is not None:
            right /= weights
        factor = tn.cat((right.new_zeros((rank, 1)), right), dim=1)
        del unfolding, u, singular, v

    last = factor.new_zeros((factor.shape[0], 2, 1))
    last[:, codes, 0] = factor[:, pattern_ids]
    return tntt.TT(cores + [last])


def _shift_operators(power, dtype):
    size = 2**power
    return [P_qtt(offset, power, dtype=dtype) for offset in (1, size - 1, size - 2)]


def _round_taps(taps, eps):
    return qtt_I_1D_round_coarse(
        {'taps': taps, 'label_count': 4}, eps=eps)['coarse_block']


@lru_cache(maxsize=64)
def _polynomial_block(fine_bits, eps, kernel, derivative):
    return qtt_I_1D_polynomial_tails(
        {'kernel': kernel, 'nc': fine_bits, 'label_count': 4},
        p_derivative=derivative, eps=eps)


def _labeled_shift_mpo(power, dtype):
    """Compress the four shift operators together before applying them."""
    left, right, farther_right = _shift_operators(power, dtype)
    identity = tntt.eye([2] * power, dtype=dtype)
    vectors = tuple(
        tntt.TT([core.flatten(1, 2) for core in operator.cores])
        for operator in (left, identity, right, farther_right)
    )
    block = _round_taps(vectors, 8 * tn.finfo(dtype).eps)
    data = [core.reshape(core.shape[0], 2, 2, core.shape[-1]) for core in block.cores[:-1]]
    return data, block.cores[-1].unsqueeze(2)


def _exact_labeled_shift_mpo(power, dtype, device):
    """Encode coarse-index offsets -1, 0, 1, 2 with binary carries."""
    carries = (-1, 0, 1)
    offsets = (*carries, 2)
    data = []
    for site in range(power):
        incoming = offsets if site == power - 1 else carries
        left_size = 1 if site == 0 else len(carries)
        core = tn.zeros((left_size, 2, 2, len(incoming)), dtype=dtype, device=device)
        for query in (0, 1):
            for right, carry in enumerate(incoming):
                propagated, source = divmod(query + carry, 2)
                left = 0 if site == 0 else carries.index(propagated)
                core[left, query, source, right] = 1
        data.append(core)
    return data, tn.eye(4, dtype=dtype, device=device).reshape(4, 4, 1, 1)


def _apply_morton_shifts(block, axis, power, operator):
    data, labels = operator
    sample = block.cores[0]
    cores = []
    rank = 1
    for site, mode in enumerate(block.N):
        if site < 3 * power and site % 3 == axis:
            core = data[site // 3].to(sample)
            rank = core.shape[-1]
        else:
            bond_identity = tn.eye(rank, dtype=sample.dtype, device=sample.device)
            physical_identity = tn.eye(mode, dtype=sample.dtype, device=sample.device)
            core = tn.einsum("ab,mn->amnb", bond_identity, physical_identity)
        cores.append(core)
    shift = tntt.TT(cores + [labels.to(sample)])
    extended = tntt.TT(block.cores + [sample.new_ones((1, 1, 1))])
    return shift @ extended


def prepare_morton_cubic(coarse, eps=1e-12):
    """Prepare periodic cubic shift labels on the Morton-interleaved axes."""
    power, remainder = divmod(len(coarse.N), 3)
    if coarse.is_ttm or remainder or power < 2 or coarse.N != [2] * (3 * power):
        raise ValueError('expected at least two coarse bits per Morton axis')

    sample = coarse.cores[0]
    operator = (_exact_labeled_shift_mpo(power, sample.dtype, sample.device)
                if eps == 0 else _labeled_shift_mpo(power, sample.dtype))
    block = coarse
    for axis in range(3):
        shifted = _apply_morton_shifts(block, axis, power, operator)
        if eps == 0:
            block = shifted
            continue
        # Start orthogonalization at the trailing labels. The reverse SVD
        # sweep then reaches the wide middle bonds after truncating the
        # left-side saturation, avoiding much larger intermediate matrices.
        reverse = tntt.TT([core.transpose(0, 2) for core in shifted.cores[::-1]])
        rounded = reverse.round(eps)
        block = tntt.TT([core.transpose(0, 2) for core in rounded.cores[::-1]])
        del shifted, reverse, rounded
    return block


def interpolate_morton_cubic(prepared, fscale, eps=1e-14, *, kernel="bspline",
                             derivatives=(0, 0, 0)):
    """Join the Morton tails, differentiating in local coarse-cell coordinates."""
    coarse = prepared.cores[:-3]
    fine_bits = fscale - len(coarse)//3
    if fine_bits < 1:
        raise ValueError('target scale must exceed the coarse scale')

    tails = [_polynomial_block(fine_bits, eps, kernel, order) for order in derivatives]
    fine = zukron3(*tails).to(
        device=coarse[0].device, dtype=coarse[0].dtype).cores
    left, middle, right = prepared.cores[-3:]
    # The three label legs in each block are in the same spatial-axis order.
    bridge = tn.einsum('aiq,qjr,rk,ic,cjd,dke->ae', left, middle, right[:, :, 0],
                       fine[0][0], fine[1], fine[2])
    first = tn.einsum('ab,bnc->anc', bridge, fine[3])
    return tntt.TT(coarse + [first] + fine[4:])


def prepare_comb_cubic(comb, eps=1e-12):
    """Prepare each comb branch's labeled coarse shifts, keeping its root mode."""
    if len(comb) != 3:
        raise ValueError('expected a three-axis comb')
    power = len(comb[0]) - 1
    if power < 2 or any(len(branch) != power + 1 for branch in comb):
        raise ValueError('expected equal coarse branch depths of at least two')

    if eps == 0:
        sample = comb[0][0]
        data, labels = _exact_labeled_shift_mpo(power, sample.dtype, sample.device)
        blocks = []
        for branch in comb:
            shifted = [tn.einsum('amnb,cnq->acmbq', op, core).flatten(0, 1).flatten(2, 3)
                       for op, core in zip(data, branch[1:], strict=True)]
            blocks.append(tntt.TT([branch[0], *shifted, labels.squeeze(2)]))
        return blocks

    shifts = _shift_operators(power, comb[0][0].dtype)
    blocks = []
    for branch in comb:
        original = tntt.TT(branch)
        # Shift the spatial cores directly, keeping the root mode untouched.
        left, right, farther_right = [
            tntt.TT([branch[0]] + [
                tn.einsum('amnb,cnq->acmbq', op.to(core), core)
                .flatten(0, 1).flatten(2, 3)
                for op, core in zip(shift.cores, branch[1:])
            ])
            for shift in shifts
        ]
        blocks.append(_round_taps((left, original, right, farther_right), eps))
    return blocks


def interpolate_comb_cubic(prepared, fscale, eps=1e-14, *, kernel="bspline",
                           derivatives=(0, 0, 0)):
    """Join the branch tails, differentiating in local coarse-cell coordinates."""
    fine_bits = fscale - (len(prepared[0].N) - 2)
    if fine_bits < 1:
        raise ValueError('target scale must exceed the coarse scale')

    branches = []
    for block, order in zip(prepared, derivatives, strict=True):
        sample = block.cores[0]
        tail = _polynomial_block(fine_bits, eps, kernel, order).to(sample.device, sample.dtype)
        result = qtt_I_1D_from_prepared(
            {'coarse_block': block, 'coarse_rounded': True, 'label_count': 4,
             'nc': fine_bits}, polynomial_tails=tail)
        branches.append(result.cores)
    return branches
