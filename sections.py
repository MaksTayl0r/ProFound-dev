"""Plain circular section resistance, compression positive, kN and kN m.

EN 1992-1-1:2004 Fig 6.1 and 3.1.7, plain strengths and 12.6.3 shear.
Section resistance only. Crediting tensile strength in shear requires separate
justification against brittle failure. No reinforcement or concrete flexural
tension is credited. The ALP grade library covers fck <= 50 MPa.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
import math

import numpy as np
from scipy.optimize import brentq

if __package__:
    from ._alp.materials import get_concrete
else:
    from _alp.materials import get_concrete


_GAUSS, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_ULTIMATE = 3.5 / 2.0  # strain in units of epsilon_c2
_PIVOT = 1 - 1 / _ULTIMATE


def _integrate(depth, strain, gradient):
    """Return N and M normalised by Ac*fcd and Ac*fcd*D, for unit diameter.

    Integrate circular strips in angular coordinates, splitting at the plateau.
    The coordinate y runs from 0 at the compressed edge to 1 at the far edge.
    """
    if depth == 0:
        return 0.0, 0.0
    split = (strain - 1) / gradient if gradient and strain > 1 else 0.0
    angles = (0.0, 2 * math.asin(math.sqrt(split)), 2 * math.asin(math.sqrt(depth)))
    force = moment = 0.0
    for start, end in zip(angles, angles[1:]):
        if end <= start:
            continue
        theta = start + (end - start) * (_GAUSS + 1) / 2
        y = np.sin(theta / 2)**2
        eps = np.clip(strain - gradient * y, 0, 1)
        strips = _WEIGHTS * np.sin(theta)**2 * (end - start) / math.pi
        stresses = strips * eps * (2 - eps)
        force += float(stresses.sum())
        moment += float(stresses @ (0.5 - y))
    return force, moment


def _ultimate_state(p):
    if p <= 1:
        return _integrate(p, _ULTIMATE, _ULTIMATE / p) if p else (0.0, 0.0)
    # Rotate about the EC2 compression pivot up to uniform compression.
    gradient = (2 - p) * _ULTIMATE
    return _integrate(1, 1 + gradient * _PIVOT, gradient)


@lru_cache(maxsize=8192)
def _flexure(n):
    if n == 0 or n == 1:
        return 0.0, n
    p = brentq(lambda x: _ultimate_state(x)[0] - n, 0, 2)
    return _ultimate_state(p)[1], min(p, 1.0)


def _moment_at_depth(n, depth):
    def state(strain):
        return _integrate(depth, strain, strain / depth)

    edge = brentq(lambda strain: state(strain)[0] - n, 0, _ULTIMATE)
    return state(edge)[1]


@lru_cache(maxsize=8192)
def _full_compression_limit(n):
    """Moment at which the far edge first reaches zero strain."""
    return _moment_at_depth(n, 1.0)


@lru_cache(maxsize=32768)
def _compressed_fraction(n, m):
    """Unit circle solution shared by both bending signs and all diameters."""
    if m == 0:
        return 1.0
    limit, min_depth = _flexure(n)
    if min_depth >= 1 or m <= _full_compression_limit(n):
        return 1.0

    def residual(depth):
        if depth == min_depth:
            return limit - m
        if depth == 1.0:
            return _full_compression_limit(n) - m
        return _moment_at_depth(n, depth) - m

    depth = min_depth if m == limit else brentq(residual, min_depth, 1.0)
    angle = 2 * math.asin(math.sqrt(depth))
    return (angle - math.sin(angle) * math.cos(angle)) / math.pi


@dataclass(frozen=True)
class SectionCheck:
    axial_kn: float
    shear_kn: float
    moment_kn_m: float
    moment_limit_kn_m: float
    shear_limit_kn: float
    passed: bool


@dataclass(frozen=True)
class PlainSection:
    diameter_m: float
    concrete_grade: str = "C30/37"
    pile_construction_factor: float = 1.1

    def __post_init__(self):
        for value in (self.diameter_m, self.pile_construction_factor):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Diameter and construction factor must be finite and positive")
        material = get_concrete(self.concrete_grade)
        if material.compressive_strength_mpa > 50:
            raise ValueError("This strain domain requires fck <= 50 MPa")

    @cached_property
    def area_m2(self):
        return math.pi * self.diameter_m**2 / 4

    @cached_property
    def strengths_mpa(self):
        material = get_concrete(self.concrete_grade)
        factor = 0.8 / (material.material_factor * self.pile_construction_factor)
        return (factor * material.compressive_strength_mpa,
                factor * 0.7 * material.tensile_strength_mpa)

    @cached_property
    def axial_limit_kn(self):
        return self.area_m2 * self.strengths_mpa[0] * 1000

    def check(self, axial_kn, shear_kn, moment_kn_m):
        """Evaluate coincident signed actions directly, independently of plot resolution."""
        if not all(math.isfinite(x) for x in (axial_kn, shear_kn, moment_kn_m)):
            raise ValueError("Section actions must be finite")
        n = axial_kn / self.axial_limit_kn
        if not 0 <= n <= 1:
            return SectionCheck(axial_kn, shear_kn, moment_kn_m, 0, 0, False)
        scale = self.axial_limit_kn * self.diameter_m
        limit, _ = _flexure(n)
        m_limit = limit * scale
        if abs(moment_kn_m) > m_limit + 1e-9:
            return SectionCheck(axial_kn, shear_kn, moment_kn_m, m_limit, 0, False)
        m = min(limit, abs(moment_kn_m) / scale)
        v_limit = self._shear_limit(axial_kn, n, m)
        return SectionCheck(axial_kn, shear_kn, moment_kn_m, m_limit, v_limit,
                            abs(shear_kn) <= v_limit + 1e-9)

    def _shear_limit(self, axial_kn, n, m):
        if n == 1:
            return 0.0
        area = self.area_m2 * _compressed_fraction(n, m)
        fcd, fctd = self.strengths_mpa
        sigma = axial_kn / (1000 * area)
        transition = fcd - 2 * math.sqrt(fctd * (fctd + fcd))
        radicand = fctd * (fctd + sigma) - (max(0, sigma - transition) / 2)**2
        return 1000 * area * math.sqrt(max(0, radicand)) / 1.5

    def envelope(self, levels=41, slices=12):
        """Closed perimeter rings at each axial level. Columns are N, V, M."""
        if levels < 3 or slices < 2:
            raise ValueError("Use at least three axial levels and two moment intervals")
        rings = []
        # Sample in unit coordinates so different diameters hit identical cache keys.
        for n in np.linspace(0, 1, levels):
            axial = n * self.axial_limit_kn
            unit_limit, _ = _flexure(n)
            limit = unit_limit * self.axial_limit_kn * self.diameter_m
            moments = np.linspace(0, unit_limit, slices + 1) if unit_limit else [0.0]
            positive = [self._shear_limit(axial, n, m) for m in moments]
            if not unit_limit:
                positive *= slices + 1
            values = positive[:0:-1] + positive
            top = [(axial, v, m) for v, m in zip(values, np.linspace(-limit, limit, len(values)))]
            rings.append(top + [(a, -v, m) for a, v, m in reversed(top)] + top[:1])
        return np.asarray(rings)

    def plot(self, levels=41, slices=12):
        """Return a rotatable Matplotlib figure. Call fig.show() or fig.savefig(...)."""
        import matplotlib.pyplot as plt
        data = self.envelope(levels, slices)
        fig = plt.figure(figsize=(9, 7), layout="constrained")
        ax = fig.add_subplot(projection="3d")
        ax.plot_surface(data[:, :, 2], data[:, :, 1], data[:, :, 0],
                        cmap="viridis", rstride=1, cstride=1, linewidth=0.25,
                        edgecolor="#17354a", alpha=0.82)
        ax.set(xlabel="Moment (kN m)", ylabel="Shear (kN)", zlabel="Compression (kN)",
               title=f"Plain concrete   |   {self.diameter_m * 1000:g} mm   |   {self.concrete_grade}")
        return fig


@dataclass(frozen=True)
class GoverningSection:
    case_label: str
    level_m: float
    face: str
    check: SectionCheck
    utilisation: float
    depth_m: float

    @property
    def severity(self):
        return (not self.check.passed, self.utilisation)


def section_checks(section: PlainSection, report):
    """Check simultaneous N, V and M at all ALP section faces and free ends."""
    for direction in report.directional_cases or (report,):
        nodes = direction.nodes
        faces = (
            ("above", nodes.shear_above_kn, nodes.moment_above_kn_m),
            ("below", nodes.shear_below_kn, nodes.moment_below_kn_m),
            ("boundary", nodes.boundary_shear_kn, nodes.boundary_moment_kn_m),
        )
        for face, forces, moments in faces:
            for i, level in enumerate(nodes.level_m):
                if face == "boundary" and i not in (0, nodes.count - 1):
                    continue
                if (face == "above" and i == 0) or (face == "below" and i == nodes.count - 1):
                    continue
                n, v, m = float(nodes.axial_force_kn[i]), float(forces[i]), float(moments[i])
                check = section.check(n, v, m)
                # Ratios are conditional on the simultaneous N and M.
                if n < 0 or n > section.axial_limit_kn:
                    ratio = math.inf
                elif abs(m) > check.moment_limit_kn_m + 1e-9:
                    ratio = abs(m) / check.moment_limit_kn_m if check.moment_limit_kn_m else math.inf
                else:
                    ratio = max(
                        n / section.axial_limit_kn,
                        abs(m) / check.moment_limit_kn_m if check.moment_limit_kn_m else 0.0,
                        abs(v) / check.shear_limit_kn if check.shear_limit_kn else (
                            math.inf if abs(v) > 1e-9 else 0.0
                        ),
                    )
                yield GoverningSection(
                    direction.case_label, float(level), face, check, ratio,
                    float(nodes.depth_below_head_m[i]),
                )


def check_report(section: PlainSection, report) -> GoverningSection:
    """Return the governing face across both directions."""
    return max(section_checks(section, report), key=lambda point: point.severity)
