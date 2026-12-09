"""Pack identity rows in fixed-rank tensor-network cores."""

from dataclasses import dataclass
from math import prod
from operator import index

import torch
from scipy.linalg import qr


def _nonpivot_mask(row_count: int, pivot_rows: torch.Tensor) -> torch.Tensor:
    mask = torch.ones(row_count, dtype=torch.bool, device=pivot_rows.device)
    mask[pivot_rows] = False
    return mask


@dataclass(frozen=True)
class PackedCore:
    """A core whose outgoing-axis unfolding contains implicit identity rows."""

    shape: tuple[int, ...]
    outgoing_axis: int
    pivot_rows: torch.Tensor
    entries: torch.Tensor
    pivot_condition: float

    @property
    def stored_entries(self) -> int:
        """Number of explicitly stored floating-point core entries."""
        return self.entries.numel()

    @property
    def pivot_index_count(self) -> int:
        return self.pivot_rows.numel()

    def unpack(self) -> torch.Tensor:
        """Restore the gauge-transformed core in its original axis order."""
        rank = self.shape[self.outgoing_axis]
        row_shape = self.shape[:self.outgoing_axis] + self.shape[self.outgoing_axis + 1:]
        row_count = prod(row_shape)
        flat = self.entries.new_empty((row_count, rank))
        flat[self.pivot_rows] = torch.eye(rank, dtype=flat.dtype, device=flat.device)
        flat[_nonpivot_mask(row_count, self.pivot_rows)] = self.entries
        return flat.reshape((*row_shape, rank)).movedim(-1, self.outgoing_axis)


@torch.no_grad()
def pack_core(core: torch.Tensor, outgoing_axis: int) -> tuple[PackedCore, torch.Tensor]:
    """Factor a real float64 core into an identity-row core and a bond factor.

    With the outgoing axis moved last and the other axes flattened into rows,
    ``original = packed.unpack() @ factor`` holds for the unfolded matrices,
    up to floating-point error. Contract axis 1 of ``factor`` against the
    parent's incident bond axis, and move axis 0 of the result to that bond's
    original position. Process cores from leaves toward the root.

    QR gives an orthonormal column basis for stable pivot selection. Pivoted
    QR of its transpose selects the rows to replace with an implicit identity.
    No bond dimensions change. Rank-deficient unfoldings are allowed, but in
    that case the transferred factor is singular instead of a gauge inverse.
    """
    if core.dtype != torch.float64 or core.layout != torch.strided:
        raise TypeError("core must be a dense real float64 tensor")
    outgoing_axis = index(outgoing_axis)
    if not -core.ndim <= outgoing_axis < core.ndim:
        raise ValueError("outgoing_axis is out of range")
    outgoing_axis %= core.ndim
    if core.numel() == 0 or not bool(torch.isfinite(core).all()):
        raise ValueError("core must be nonempty and finite")

    rank = core.shape[outgoing_axis]
    flat = core.movedim(outgoing_axis, -1).reshape(-1, rank)
    if flat.shape[0] < rank:
        raise ValueError("outgoing bond dimension exceeds the number of unfolded rows")

    basis, triangular = torch.linalg.qr(flat, mode="reduced")
    _, permutation = qr(basis.mT.cpu().numpy(), mode="r", pivoting=True)
    pivot_rows = torch.as_tensor(permutation[:rank].copy(), dtype=torch.long, device=core.device)
    pivot_block = basis.index_select(0, pivot_rows)
    remaining = basis[_nonpivot_mask(flat.shape[0], pivot_rows)]
    entries = torch.linalg.solve(pivot_block.mT, remaining.mT).mT.contiguous()
    packed = PackedCore(tuple(core.shape), outgoing_axis, pivot_rows, entries,
                        float(torch.linalg.cond(pivot_block)))
    return packed, pivot_block @ triangular
