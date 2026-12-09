"""Pointwise Gaussian convolution of the binary 3D wing used by the benchmark.

The z integral is analytic. Gauss-Legendre quadrature integrates x and y in
conditional Gaussian probability coordinates over the finite wing support.
This avoids constructing a dense grid or sampling a discontinuous z mask.
"""

from operator import index

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr, ndtri

from metrics.mutils import chord, wing_mask_pc, y_t, z_planform
from src.qtt_interpolation.qtt_tucker_cross import _coordinates


AXIS_MIN = np.array([-2.0, -2.0, -1 / 16])
AXIS_SPAN = -2 * AXIS_MIN


class GaussianWing:
    """Approximate the convolution with a normalized, axis-aligned Gaussian.

    ``sigma_fraction`` gives standard deviation as a fraction of each full
    benchmark axis span. For example, 1/64 gives physical standard deviations
    (1/16, 1/16, 1/512). A three-element positive array specifies anisotropic
    fractions. A zero fraction leaves that coordinate unsmoothed. All-zero
    fractions evaluate the original binary wing.

    ``quadrature_order`` is the number of nodes on each of x and y. The
    positive-width oracle therefore evaluates that many squared wing-surface
    locations per input point, with no z quadrature. Outside the finite wing
    the original function is extended by zero before convolution.
    """

    def __init__(self, bits, sigma_fraction=1 / 64, quadrature_order=12, batch_size=256):
        self.bits = index(bits)
        if not 1 <= self.bits <= 21:
            raise ValueError("bits must be between 1 and 21")
        self.quadrature_order = index(quadrature_order)
        self.batch_size = index(batch_size)
        if self.quadrature_order < 1 or self.batch_size < 1:
            raise ValueError("quadrature_order and batch_size must be positive")
        try:
            fractions = np.broadcast_to(np.asarray(sigma_fraction, dtype=float), (3,)).copy()
        except ValueError as error:
            raise ValueError("sigma_fraction must be a scalar or a three-element array") from error
        if not np.all(np.isfinite(fractions)) or np.any(fractions < 0):
            raise ValueError("sigma_fraction must be finite and nonnegative")
        self.sigma_fraction = fractions
        self.sigma = fractions * AXIS_SPAN
        nodes, weights = leggauss(self.quadrature_order)
        self.nodes = (nodes + 1) / 2
        self.weights = weights / 2

    def __call__(self, indices):
        coordinates = _coordinates(indices, self.bits)
        points = AXIS_MIN + AXIS_SPAN * coordinates / (1 << self.bits)
        return self.evaluate_points(points)

    def _conditional_nodes(self, means, sigma, half_width):
        if sigma == 0:
            mass = (np.abs(means) <= half_width).astype(float)
            return np.repeat(means[:, None], self.quadrature_order, axis=1), mass
        # Reflect negative means so that both CDF bounds never lie near one.
        signs = np.where(means < 0, -1.0, 1.0)
        means = np.abs(means)
        lower = ndtr((-half_width - means) / sigma)
        mass = ndtr((half_width - means) / sigma) - lower
        probabilities = lower[:, None] + mass[:, None] * self.nodes
        probabilities = np.clip(probabilities, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        values = signs[:, None] * (means[:, None] + sigma * ndtri(probabilities))
        return np.clip(values, -half_width, half_width), mass

    def evaluate_points(self, points):
        """Evaluate rows of physical x, y, z coordinates, including outside the box."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("points must be finite physical coordinate rows of shape (m, 3)")
        if not np.any(self.sigma):
            return np.asarray(wing_mask_pc(*points.T))

        result = np.zeros(len(points))
        for start in range(0, len(points), self.batch_size):
            batch = points[start:start + self.batch_size]
            x, x_mass = self._conditional_nodes(batch[:, 0], self.sigma[0], 1.0)
            y, y_mass = self._conditional_nodes(batch[:, 1], self.sigma[1], 0.5)
            mass = x_mass * y_mass
            active = mass > 1e-14
            if not np.any(active):
                continue
            x, y = x[active], y[active]
            half_thickness = chord(x[:, :, None]) * y_t(y[:, None, :] + 0.5)
            center = z_planform(x)[:, :, None]
            distance = np.abs(batch[active, 2, None, None] - center)
            if self.sigma[2] == 0:
                probability = (distance <= half_thickness).astype(float)
            else:
                probability = (ndtr((half_thickness - distance) / self.sigma[2])
                               - ndtr((-half_thickness - distance) / self.sigma[2]))
            integral = np.einsum("bij,i,j->b", probability, self.weights, self.weights)
            result[start + np.flatnonzero(active)] = mass[active] * integral
        return np.clip(result, 0.0, 1.0)
