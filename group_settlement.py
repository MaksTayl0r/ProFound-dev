"""Elastic vertical pile interaction for a rigid cap with optional biaxial rotation.

Randolph, PIGLET 6.2 manual (2021), sections 3.1-3.2. Units: m, MPa, kN, mm.
The load is the net applied vertical increment at the cap. The response is
linear, with no yielding, soil contact below the cap or group capacity check.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import warnings

import numpy as np
from scipy.integrate import quad

if __package__:
    from .axial import elastic_settlement_mm, _positive_real, _finite_real, _nonnegative_real
else:
    from axial import elastic_settlement_mm, _positive_real, _finite_real, _nonnegative_real


class InvalidLayoutError(ValueError):
    """The pile shafts overlap or the cap lacks independent supports."""


@dataclass(frozen=True)
class GroupPile:
    x_m: float
    y_m: float
    length_m: float
    diameter_m: float
    pile_modulus_mpa: float

    def __post_init__(self):
        _finite_real(self.x_m, "x_m")
        _finite_real(self.y_m, "y_m")
        for name in ("length_m", "diameter_m", "pile_modulus_mpa"):
            _positive_real(getattr(self, name), name)


@dataclass(frozen=True)
class GroupSettlement:
    settlement_mm: float
    reactions_kn: tuple[float, ...]
    stiffness_kn_per_mm: float
    flexibility_mm_per_kn: np.ndarray
    influence_radii_m: tuple[float, ...]
    rotation_x_rad: float
    rotation_y_rad: float
    head_settlements_mm: tuple[float, ...]

    @property
    def max_settlement_mm(self):
        return max(self.head_settlements_mm)


@dataclass(frozen=True)
class _Response:
    length: float
    radius: float
    influence: float
    flexibility: float
    mu: float
    omega: float


def _response(pile, g0, gradient, nu, xi, allowance):
    length, diameter = pile.length_m, pile.diameter_m
    gl = _positive_real(g0 + gradient * length, "shaft tip shear modulus")
    gm = (g0 + gl) / 2
    rm = 2.5 * diameter + (0.25 + xi * (2.5 * gm / gl * (1 - nu) - 0.25)) * length
    # The plan-area correction affects interaction, not the isolated response.
    flexibility = elastic_settlement_mm(
        diameter, length, 1.0, pile_modulus_mpa=pile.pile_modulus_mpa,
        g_tip_mpa=gl, g_mean_mpa=gm, g_base_mpa=gl / xi, poisson=nu,
        influence_radius_m=rm,
    )
    influence = rm + allowance
    radius = diameter / 2
    zeta = math.log(influence / radius)
    mu = math.sqrt(2 * gl / (zeta * pile.pile_modulus_mpa)) / radius
    ea = pile.pile_modulus_mpa * math.pi * radius**2
    toe_stiffness = 4 * radius * (gl / xi) / (1 - nu)
    return _Response(length, radius, influence, flexibility, mu, toe_stiffness / (ea * mu))


@lru_cache(maxsize=4096)
def _diffraction(source, receiver):
    """Shaft displacement overlap, integrated over the shorter (receiving) pile.

    The source displacement is normalised at its head. The receiver weighting
    is its unit-head-load shaft transfer density. For identical piles the
    integral is Eq. 12. For unequal lengths this is an approximate extension.
    Use scaled exponentials to avoid overflow for long piles.
    """
    def profile(pile, z, force):
        reflection = (1 - pile.omega) / (1 + pile.omega)
        reflected = reflection * math.exp(-2 * pile.mu * pile.length)
        denominator = 1 - reflected if force else 1 + reflected
        return (math.exp(-pile.mu * z)
                + reflection * math.exp(-pile.mu * (2 * pile.length - z))) / denominator

    def overlap(z):
        return receiver.mu * profile(receiver, z, True) * profile(source, z, False)

    # Beyond 40 decay lengths the remaining contribution is below double precision.
    end = min(receiver.length, 40 / (receiver.mu + source.mu))
    return quad(overlap, 0, end, epsabs=1e-12, epsrel=1e-11)[0]


def _mutual(a, b, spacing):
    def induced(source, receiver):
        if spacing >= source.influence:
            return 0.0
        attenuation = math.log(source.influence / spacing) / math.log(source.influence / source.radius)
        return source.flexibility * attenuation * _diffraction(source, receiver)

    if a.length == b.length and a != b:
        # Equal length, differing sections: average the two reciprocal estimates.
        return (induced(a, b) + induced(b, a)) / 2
    return induced(a, b) if a.length >= b.length else induced(b, a)


def rigid_cap_settlement(
    piles, total_load_kn: float, *, g_surface_mpa: float, poisson: float,
    g_gradient_mpa_per_m: float = 0.0, tip_to_base_ratio: float = 1.0,
    group_radius_allowance_m: float = 0.0, allow_rotation: bool = True,
    moment_x_knm: float = 0.0, moment_y_knm: float = 0.0,
) -> GroupSettlement:
    """Return movement at (0,0) and signed reactions in input order.

    Vertical, fully embedded piles share a ground level. G(z) = G0 + gradient*z.
    tip_to_base_ratio is GL/Gb. Supply the group plan allowance explicitly
    when known. The default applies no extra plan correction. With downward z,
    Mx = sum(y Q), My = -sum(x Q) about (0,0) including load eccentricity.
    Head movement in mm is w0 + 1000*(y*rotation_x_rad - x*rotation_y_rad).
    Stiffness is for a unit vertical load at the origin with zero moments.
    Set allow_rotation=False for the original translation-only benchmark.
    """
    piles = tuple(piles)
    if not piles or not all(isinstance(p, GroupPile) for p in piles):
        raise ValueError("Supply at least one GroupPile")
    load = _nonnegative_real(total_load_kn, "total_load_kn")
    g0 = _nonnegative_real(g_surface_mpa, "g_surface_mpa")
    gradient = _finite_real(g_gradient_mpa_per_m, "g_gradient_mpa_per_m")
    nu = _finite_real(poisson, "poisson")
    if not -1 < nu <= 0.5:
        raise ValueError("Poisson ratio must be in (-1, 0.5]")
    xi = _positive_real(tip_to_base_ratio, "tip_to_base_ratio")
    extra = _nonnegative_real(group_radius_allowance_m, "group_radius_allowance_m")
    mx = _finite_real(moment_x_knm, "moment_x_knm")
    my = _finite_real(moment_y_knm, "moment_y_knm")
    if allow_rotation:
        basis = np.array([(1., p.y_m, -p.x_m) for p in piles])
        if len(piles) < 3 or np.linalg.matrix_rank(basis) < 3:
            raise InvalidLayoutError("A rotating cap needs three non-collinear supports")
        target = np.array([load, mx, my])
    else:
        if mx or my:
            raise ValueError("Applied moments require allow_rotation=True")
        basis = np.ones((len(piles), 1))
        target = np.array([load])
    responses = [_response(p, g0, gradient, nu, xi, extra) for p in piles]
    if max(p.length_m for p in piles) > 4 * min(p.length_m for p in piles):
        warnings.warn("Length ratio exceeds 4. Unequal-length interaction is uncertain.", stacklevel=2)
    matrix = np.diag([p.flexibility for p in responses])
    for i, a in enumerate(piles):
        for j in range(i):
            b = piles[j]
            spacing = math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)
            if spacing < (a.diameter_m + b.diameter_m) / 2:
                raise InvalidLayoutError(f"Piles {j+1} and {i+1} overlap")
            matrix[i, j] = matrix[j, i] = _mutual(responses[i], responses[j], spacing)

    # F q = B d and B.T q = target, with rotations in milliradians.
    try:
        factor = np.linalg.cholesky(matrix)
        influence = np.linalg.solve(factor.T, np.linalg.solve(factor, basis))
        compliance = np.linalg.solve(basis.T @ influence, np.eye(len(target)))
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("Unstable cap or invalid group flexibility") from exc
    motion = compliance @ target
    reactions = influence @ motion
    heads = basis @ motion
    if not (np.allclose(matrix @ reactions, heads, rtol=1e-9, atol=1e-10)
            and np.allclose(basis.T @ reactions, target, rtol=1e-9, atol=1e-8)):
        raise ArithmeticError("Rigid cap compatibility or equilibrium failed")
    rx, ry = motion[1:] / 1000 if allow_rotation else (0., 0.)
    matrix.setflags(write=False)
    return GroupSettlement(float(motion[0]), tuple(map(float, reactions)),
                           float(1 / compliance[0, 0]), matrix,
                           tuple(p.influence for p in responses),
                           float(rx), float(ry), tuple(map(float, heads)))
