"""Vertical stresses and tributary elasto-plastic Winkler springs.

The soil reaction attached to a mesh node represents the soil between the
midpoints to the adjacent nodes.  A node at a stratum boundary therefore owns
two independent sub-springs, one for each stratum.  Keeping those components
separate lets the nonlinear solver yield them independently while their
elastic stiffnesses still add at the common lateral degree of freedom.
"""

from __future__ import annotations

import math
from functools import lru_cache
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .brinch_hansen import brinch_hansen_coefficients
from .mesh import PileMesh, build_mesh
from .models import AnalysisInput, GroundwaterData, PileData, SoilLayer, SoilProfile

FloatArray = NDArray[np.float64]

# Abscissae and weights for four-point Gauss-Legendre quadrature on [-1, 1].
# They are constants rather than generated at runtime so the integration rule
# used for passive capacity is explicit and reproducible.
_GAUSS_POINTS = np.array(
    [-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526]
)
_GAUSS_WEIGHTS = np.array(
    [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]
)


def _finite_level(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("level_m must be finite")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("level_m must be finite") from exc
    if not math.isfinite(converted):
        raise ValueError("level_m must be finite")
    return converted


def _readonly(values: Sequence[float]) -> FloatArray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class SoilStress:
    """Total, pore-water, and effective vertical stress at one level."""

    level_m: float
    total_stress_kpa: float
    pore_pressure_kpa: float
    effective_stress_kpa: float

    @property
    def total_vertical_stress_kpa(self) -> float:
        return self.total_stress_kpa

    @property
    def effective_vertical_stress_kpa(self) -> float:
        return self.effective_stress_kpa


def total_vertical_stress_kpa(soil: SoilProfile, level_m: float) -> float:
    """Return surcharge plus exact layered overburden stress in kPa.

    A unit weight in kN/m3 multiplied by a penetrated layer thickness in
    metres gives kN/m2, numerically identical to kPa.
    """

    if not isinstance(soil, SoilProfile):
        raise TypeError("soil must be SoilProfile")
    level = _finite_level(level_m)
    tolerance = 1.0e-9
    if level > soil.top_level_m + tolerance or level < soil.bottom_level_m - tolerance:
        raise ValueError(
            f"level {level:g} m lies outside the soil profile "
            f"[{soil.bottom_level_m:g}, {soil.top_level_m:g}] mOD"
        )
    level = min(max(level, soil.bottom_level_m), soil.top_level_m)

    total = soil.surcharge_kpa
    for layer in soil.layers:
        penetrated_thickness = min(max(layer.top_level_m - level, 0.0), layer.thickness_m)
        total += layer.unit_weight_kn_m3 * penetrated_thickness
    return float(total)


def vertical_stress_at_level(
    soil: SoilProfile, groundwater: GroundwaterData, level_m: float
) -> SoilStress:
    """Return total stress, hydrostatic pore pressure, and their difference."""

    if not isinstance(groundwater, GroundwaterData):
        raise TypeError("groundwater must be GroundwaterData")
    level = _finite_level(level_m)
    total = total_vertical_stress_kpa(soil, level)
    pore_pressure = groundwater.pressure_kpa(level)
    return SoilStress(
        level_m=level,
        total_stress_kpa=total,
        pore_pressure_kpa=pore_pressure,
        effective_stress_kpa=total - pore_pressure,
    )


def effective_vertical_stress_kpa(
    soil: SoilProfile, groundwater: GroundwaterData, level_m: float
) -> float:
    """Return ``total vertical stress - hydrostatic pore pressure`` in kPa."""

    return vertical_stress_at_level(soil, groundwater, level_m).effective_stress_kpa


# Short name for code that already establishes the vertical-stress context.
stress_at_level = vertical_stress_at_level


@dataclass(frozen=True)
class SoilSpringComponent:
    """One stratum's contribution to a node's tributary Winkler spring."""

    node_index: int
    layer_index: int
    layer_name: str
    top_level_m: float
    bottom_level_m: float
    tributary_length_m: float
    stiffness_kn_per_m: float
    plastic_limit_kn: float
    average_kq: float
    average_kc: float
    average_effective_stress_kpa: float
    average_strength_kpa: float
    representative_level_m: float

    @property
    def yield_force_kn(self) -> float:
        """Alias for the one-sided passive plastic limit."""

        return self.plastic_limit_kn

    @property
    def plastic_force_kn(self) -> float:
        return self.plastic_limit_kn


@dataclass(frozen=True)
class NodalSoilSpring:
    """Aggregate view of all independently yielding components at one node."""

    node_index: int
    level_m: float
    depth_m: float
    components: tuple[SoilSpringComponent, ...]

    @property
    def tributary_length_m(self) -> float:
        return float(sum(item.tributary_length_m for item in self.components))

    @property
    def stiffness_kn_per_m(self) -> float:
        return float(sum(item.stiffness_kn_per_m for item in self.components))

    @property
    def plastic_limit_kn(self) -> float:
        return float(sum(item.plastic_limit_kn for item in self.components))

    @property
    def yield_force_kn(self) -> float:
        return self.plastic_limit_kn

    @property
    def plastic_force_kn(self) -> float:
        return self.plastic_limit_kn


@dataclass(frozen=True)
class SoilSpringSystem(Sequence[NodalSoilSpring]):
    """Nodal spring aggregates plus solver-ready stiffness/limit arrays."""

    springs: tuple[NodalSoilSpring, ...]

    def __len__(self) -> int:
        return len(self.springs)

    def __getitem__(self, index: int | slice) -> NodalSoilSpring | tuple[NodalSoilSpring, ...]:
        return self.springs[index]

    def __iter__(self) -> Iterator[NodalSoilSpring]:
        return iter(self.springs)

    @property
    def nodes(self) -> tuple[NodalSoilSpring, ...]:
        return self.springs

    @property
    def components(self) -> tuple[SoilSpringComponent, ...]:
        return tuple(component for spring in self.springs for component in spring.components)

    @property
    def tributary_length_m(self) -> FloatArray:
        return _readonly([spring.tributary_length_m for spring in self.springs])

    @property
    def stiffness_kn_per_m(self) -> FloatArray:
        return _readonly([spring.stiffness_kn_per_m for spring in self.springs])

    @property
    def plastic_limit_kn(self) -> FloatArray:
        return _readonly([spring.plastic_limit_kn for spring in self.springs])

    @property
    def nodal_stiffness_kn_per_m(self) -> FloatArray:
        return self.stiffness_kn_per_m

    @property
    def nodal_plastic_limit_kn(self) -> FloatArray:
        return self.plastic_limit_kn

    @property
    def component_node_indices(self) -> NDArray[np.intp]:
        result = np.asarray([item.node_index for item in self.components], dtype=np.intp)
        result.setflags(write=False)
        return result

    def diagnostics(self) -> dict[str, float | int]:
        """Return compact conservation and magnitude checks for reporting."""

        return {
            "node_count": len(self.springs),
            "component_count": len(self.components),
            "supported_node_count": sum(bool(spring.components) for spring in self.springs),
            "total_tributary_length_m": float(np.sum(self.tributary_length_m)),
            "total_initial_stiffness_kn_per_m": float(np.sum(self.stiffness_kn_per_m)),
            "total_plastic_limit_kn": float(np.sum(self.plastic_limit_kn)),
        }


@dataclass(frozen=True)
class _IntegratedComponent:
    plastic_limit_kn: float
    average_kq: float
    average_kc: float
    average_effective_stress_kpa: float
    average_strength_kpa: float


def _gauss_segments(
    top_level_m: float, bottom_level_m: float, groundwater: GroundwaterData
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Yield four-point rules, splitting the pore-pressure kink exactly."""

    breaks = [top_level_m, bottom_level_m]
    if bottom_level_m < groundwater.water_level_m < top_level_m:
        breaks.insert(1, groundwater.water_level_m)
    for segment_top, segment_bottom in zip(breaks[:-1], breaks[1:], strict=True):
        half_length = 0.5 * (segment_top - segment_bottom)
        midpoint = 0.5 * (segment_top + segment_bottom)
        # Reversing the usual coordinate direction has no effect on weights:
        # physical depth increases while datum level decreases.
        levels = midpoint - half_length * _GAUSS_POINTS
        weights = half_length * _GAUSS_WEIGHTS
        yield levels, weights


@lru_cache(maxsize=32768)
def _integrate_component(
    soil: SoilProfile,
    groundwater: GroundwaterData,
    layer: SoilLayer,
    top_level_m: float,
    bottom_level_m: float,
    diameter_m: float,
) -> _IntegratedComponent:
    length = top_level_m - bottom_level_m
    integrals = np.zeros(5, dtype=float)
    for levels, weights in _gauss_segments(top_level_m, bottom_level_m, groundwater):
        effective_stress = np.asarray(
            [effective_vertical_stress_kpa(soil, groundwater, level) for level in levels]
        )
        strength = np.asarray(
            [layer.undrained_shear_strength_kpa(float(level)) for level in levels]
        )
        depth_below_surface = soil.top_level_m - levels
        coefficients = brinch_hansen_coefficients(
            layer.friction_angle_deg, depth_below_surface / diameter_m
        )
        kq = np.asarray(coefficients.kq, dtype=float)
        kc = np.asarray(coefficients.kc, dtype=float)
        passive_pressure = kq * effective_stress + kc * strength

        integrals += np.array(
            [
                np.dot(weights, passive_pressure),
                np.dot(weights, kq),
                np.dot(weights, kc),
                np.dot(weights, effective_stress),
                np.dot(weights, strength),
            ]
        )

    plastic_limit = diameter_m * integrals[0]
    if plastic_limit < -1.0e-10:
        raise ValueError(
            "calculated passive spring limit is negative; check pore pressure and surcharge"
        )
    return _IntegratedComponent(
        plastic_limit_kn=max(float(plastic_limit), 0.0),
        average_kq=float(integrals[1] / length),
        average_kc=float(integrals[2] / length),
        average_effective_stress_kpa=float(integrals[3] / length),
        average_strength_kpa=float(integrals[4] / length),
    )


def generate_soil_springs(
    mesh: PileMesh,
    pile: PileData,
    soil: SoilProfile,
    groundwater: GroundwaterData,
    *,
    soil_stiffness_factor: float,
) -> SoilSpringSystem:
    """Build stratum-split tributary springs for every pile mesh node."""

    if not isinstance(mesh, PileMesh):
        raise TypeError("mesh must be PileMesh")
    if not isinstance(pile, PileData):
        raise TypeError("pile must be PileData")
    if not isinstance(soil, SoilProfile):
        raise TypeError("soil must be SoilProfile")
    if not isinstance(groundwater, GroundwaterData):
        raise TypeError("groundwater must be GroundwaterData")
    if isinstance(soil_stiffness_factor, (bool, np.bool_)):
        raise ValueError("soil_stiffness_factor must be finite and greater than zero")
    try:
        stiffness_factor = float(soil_stiffness_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("soil_stiffness_factor must be finite and greater than zero") from exc
    if not math.isfinite(stiffness_factor) or stiffness_factor <= 0.0:
        raise ValueError("soil_stiffness_factor must be finite and greater than zero")
    tolerance = 1.0e-9
    if (
        abs(mesh.head_level_m - pile.head_level_m) > tolerance
        or abs(mesh.toe_level_m - pile.toe_level_m) > tolerance
    ):
        raise ValueError("mesh head and toe must match the supplied pile")

    nodal_springs: list[NodalSoilSpring] = []
    last_node = mesh.node_count - 1
    for node_index, (node_level, node_depth) in enumerate(
        zip(mesh.levels_m, mesh.depths_m, strict=True)
    ):
        raw_top = (
            pile.head_level_m
            if node_index == 0
            else 0.5 * (mesh.levels_m[node_index - 1] + node_level)
        )
        raw_bottom = (
            pile.toe_level_m
            if node_index == last_node
            else 0.5 * (node_level + mesh.levels_m[node_index + 1])
        )
        cell_top = min(float(raw_top), soil.top_level_m)
        cell_bottom = max(float(raw_bottom), soil.bottom_level_m)
        components: list[SoilSpringComponent] = []

        if cell_top > cell_bottom:
            for layer_index, layer in enumerate(soil.layers):
                component_top = min(cell_top, layer.top_level_m)
                component_bottom = max(cell_bottom, layer.bottom_level_m)
                tributary_length = component_top - component_bottom
                if tributary_length <= 0.0:
                    continue
                integrated = _integrate_component(
                    soil,
                    groundwater,
                    layer,
                    component_top,
                    component_bottom,
                    pile.diameter_m,
                )
                components.append(
                    SoilSpringComponent(
                        node_index=node_index,
                        layer_index=layer_index,
                        layer_name=layer.name,
                        top_level_m=component_top,
                        bottom_level_m=component_bottom,
                        tributary_length_m=tributary_length,
                        stiffness_kn_per_m=(
                            layer.lateral_modulus_mpa
                            * 1_000.0
                            * stiffness_factor
                            * tributary_length
                        ),
                        plastic_limit_kn=integrated.plastic_limit_kn,
                        average_kq=integrated.average_kq,
                        average_kc=integrated.average_kc,
                        average_effective_stress_kpa=(integrated.average_effective_stress_kpa),
                        average_strength_kpa=integrated.average_strength_kpa,
                        representative_level_m=0.5 * (component_top + component_bottom),
                    )
                )

        nodal_springs.append(
            NodalSoilSpring(
                node_index=node_index,
                level_m=float(node_level),
                depth_m=float(node_depth),
                components=tuple(components),
            )
        )

    return SoilSpringSystem(tuple(nodal_springs))


def build_soil_springs(case: AnalysisInput, mesh: PileMesh | None = None) -> SoilSpringSystem:
    """Build the soil spring system for a complete analysis case."""

    if not isinstance(case, AnalysisInput):
        raise TypeError("case must be AnalysisInput")
    pile_mesh = build_mesh(case) if mesh is None else mesh
    return scheduled_springs(tuple(pile_mesh.levels_m), case.pile, case.soil,
                             case.groundwater, case.general.soil_stiffness_factor)


@lru_cache(maxsize=2048)
def scheduled_springs(levels, pile, soil, groundwater, factor):
    """Immutable ALP systems shared by schedules, load cases and both N*y signs."""
    mesh = PileMesh(np.asarray(levels), pile.head_level_m - np.asarray(levels))
    return generate_soil_springs(mesh, pile, soil, groundwater, soil_stiffness_factor=factor)


SoilSpring = NodalSoilSpring
SpringComponent = SoilSpringComponent


__all__ = [
    "NodalSoilSpring",
    "SoilSpring",
    "SoilSpringComponent",
    "SoilSpringSystem",
    "SoilStress",
    "SpringComponent",
    "build_soil_springs",
    "effective_vertical_stress_kpa",
    "generate_soil_springs",
    "stress_at_level",
    "total_vertical_stress_kpa",
    "vertical_stress_at_level",
]
