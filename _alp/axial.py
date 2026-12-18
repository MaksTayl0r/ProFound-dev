"""Axial pile capacity and nonlinear load-transfer analysis for solid circular piles.

The implementation follows the conventional method families used by Oasys Pile:
undrained alpha shaft resistance, drained beta / earth-pressure shaft resistance,
Nc*cu or Nq*sigma'v end bearing, optional user-specified limiting stresses, and
compression/tension capacity checks.  Load transfer is solved with elastic-perfectly-
plastic t-z shaft springs and a compression-only q-z toe spring.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from .mesh import PileMesh
from .models import AnalysisInput, SoilLayer
from .soil import effective_vertical_stress_kpa

FloatArray = NDArray[np.float64]


class AxialConvergenceError(RuntimeError):
    """Axial load transfer failed to converge or satisfy equilibrium."""


class AxialCapacityError(RuntimeError):
    """Applied axial head load exceeds the modelled ultimate geotechnical resistance."""

    def __init__(
        self,
        direction: str,
        applied_kn: float,
        capacity_kn: float,
        *,
        design_capacity_kn: float | None = None,
        shaft_capacity_kn: float | None = None,
        base_capacity_kn: float | None = None,
        capacity_label: str | None = None,
    ) -> None:
        self.direction = direction
        self.applied_kn = float(applied_kn)
        self.capacity_kn = float(capacity_kn)
        self.design_capacity_kn = (
            None if design_capacity_kn is None else float(design_capacity_kn)
        )
        self.shaft_capacity_kn = (
            None if shaft_capacity_kn is None else float(shaft_capacity_kn)
        )
        self.base_capacity_kn = (
            None if base_capacity_kn is None else float(base_capacity_kn)
        )
        self.capacity_label = capacity_label
        self.utilisation = (
            self.applied_kn / self.capacity_kn if self.capacity_kn > 0.0 else float("inf")
        )
        self.excess_kn = max(0.0, self.applied_kn - self.capacity_kn)
        super().__init__(
            f"GEOTECHNICAL AXIAL FAILURE — applied {direction} head load "
            f"{self.applied_kn:.6g} kN exceeds ultimate {direction} resistance "
            f"{self.capacity_kn:.6g} kN (ultimate utilisation {self.utilisation:.3f}). "
            "No static t-z/q-z equilibrium exists at this load, so the coupled lateral/RC "
            "solution is not physically defined beyond this point."
        )


@dataclass(frozen=True)
class AxialLayerCapacity:
    layer_name: str
    top_level_m: float
    bottom_level_m: float
    shaft_compression_kn: float
    shaft_tension_kn: float


@dataclass(frozen=True)
class AxialResult:
    displacement_m: FloatArray
    axial_force_kn: FloatArray
    shaft_stress_kpa: FloatArray
    shaft_force_kn: FloatArray
    toe_force_kn: float
    toe_pressure_kpa: float
    ultimate_shaft_compression_kn: float
    ultimate_shaft_tension_kn: float
    ultimate_base_compression_kn: float
    ultimate_compression_kn: float
    ultimate_tension_kn: float
    design_compression_kn: float
    design_tension_kn: float
    utilisation: float
    capacity_label: str
    layer_capacities: tuple[AxialLayerCapacity, ...]


@dataclass(frozen=True)
class AxialCapacitySummary:
    ultimate_shaft_compression_kn: float
    ultimate_shaft_tension_kn: float
    ultimate_base_compression_kn: float
    ultimate_compression_kn: float
    ultimate_tension_kn: float
    design_compression_kn: float
    design_tension_kn: float
    capacity_label: str
    layer_capacities: tuple[AxialLayerCapacity, ...]


def axial_capacity_summary(case: AnalysisInput) -> AxialCapacitySummary:
    """Return axial geotechnical resistances without solving t-z/q-z displacement.

    Shaft resistance is integrated directly through each intersected soil layer
    using Gauss-Legendre quadrature, so this is fast enough for geometry searches
    and does not depend on the lateral-analysis mesh.
    """
    if not case.axial_design.enabled:
        raise ValueError("axial geotechnical design must be enabled for a depth search")
    toe = float(case.pile.toe_level_m)
    if toe < case.soil.bottom_level_m - 1.0e-9:
        raise ValueError(
            f"pile toe {toe:g} mOD lies below soil profile bottom "
            f"{case.soil.bottom_level_m:g} mOD"
        )
    perimeter = math.pi * case.pile.diameter_m
    qx, qw = np.polynomial.legendre.leggauss(8)
    rows: list[AxialLayerCapacity] = []
    total_qsc = 0.0
    total_qst = 0.0
    shaft_top = min(case.pile.head_level_m, case.soil.top_level_m)
    for layer in case.soil.layers:
        upper = min(shaft_top, layer.top_level_m)
        lower = max(toe, layer.bottom_level_m)
        if upper <= lower + 1.0e-12:
            continue
        mid = 0.5 * (upper + lower)
        half = 0.5 * (upper - lower)
        levels = mid + half * qx
        integral_kpa_m = half * float(
            np.dot(qw, [
                _layer_shaft_stress(case, layer, float(level)) for level in levels
            ])
        )
        shaft_c = perimeter * integral_kpa_m
        shaft_t = shaft_c * case.axial_design.tension_shaft_factor
        total_qsc += shaft_c
        total_qst += shaft_t
        rows.append(
            AxialLayerCapacity(
                layer.name, float(upper), float(lower),
                float(shaft_c), float(shaft_t)
            )
        )
    qb_kpa = _base_stress(case)
    base = qb_kpa * case.pile.cross_section_area_m2
    ultimate_c = total_qsc + base
    ultimate_t = total_qst
    design_c, design_t, label = _design_capacities(
        case, total_qsc, base, total_qst
    )
    return AxialCapacitySummary(
        ultimate_shaft_compression_kn=float(total_qsc),
        ultimate_shaft_tension_kn=float(total_qst),
        ultimate_base_compression_kn=float(base),
        ultimate_compression_kn=float(ultimate_c),
        ultimate_tension_kn=float(ultimate_t),
        design_compression_kn=float(design_c),
        design_tension_kn=float(design_t),
        capacity_label=label,
        layer_capacities=tuple(rows),
    )


def _nq(phi_deg: float) -> float:
    """Classical surcharge bearing factor; explicit and monotonic in phi."""
    phi = math.radians(max(0.0, min(60.0, phi_deg)))
    if abs(phi) < 1e-12:
        return 1.0
    return math.exp(math.pi * math.tan(phi)) * math.tan(math.pi / 4 + phi / 2) ** 2


def _layer_shaft_stress(case: AnalysisInput, layer: SoilLayer, level_m: float) -> float:
    a = case.axial_design
    method = a.shaft_method
    if method == "auto":
        method = "alpha" if layer.friction_angle_deg <= 1e-9 else "beta"
    if method == "specified":
        value = a.specified_shaft_stress_kpa
    elif method == "alpha":
        value = a.alpha * layer.undrained_shear_strength_kpa(level_m)
    elif method == "beta":
        sv = max(0.0, effective_vertical_stress_kpa(case.soil, case.groundwater, level_m))
        value = (a.beta if layer.shaft_beta is None else layer.shaft_beta) * sv
    elif method == "earth_pressure":
        sv = max(0.0, effective_vertical_stress_kpa(case.soil, case.groundwater, level_m))
        value = a.earth_pressure_k * sv * math.tan(math.radians(a.interface_friction_angle_deg))
    else:  # guarded by model validation
        raise ValueError(f"unsupported shaft method {method!r}")
    if a.shaft_limit_kpa is not None:
        value = min(value, a.shaft_limit_kpa)
    return max(0.0, float(value))


def _base_stress(case: AnalysisInput) -> float:
    a = case.axial_design
    layer = case.soil.layer_at_level(case.pile.toe_level_m)
    method = a.base_method
    if method == "auto":
        method = "nc" if layer.friction_angle_deg <= 1e-9 else "nq"
    if method == "specified":
        qb = a.specified_base_stress_kpa
    elif method == "nc":
        embedment = case.soil.top_level_m - case.pile.toe_level_m
        nc = 0.0 if embedment < 2.0 * case.pile.diameter_m else a.nc
        qb = nc * layer.undrained_shear_strength_kpa(case.pile.toe_level_m)
    elif method == "nq":
        sv = max(0.0, effective_vertical_stress_kpa(case.soil, case.groundwater, case.pile.toe_level_m))
        nq = a.nq if a.nq is not None else _nq(layer.friction_angle_deg)
        qb = nq * sv
    else:
        raise ValueError(f"unsupported base method {method!r}")
    if a.base_limit_kpa is not None:
        qb = min(qb, a.base_limit_kpa)
    return max(0.0, float(qb))


def _tributary_lengths(mesh: PileMesh) -> FloatArray:
    z = np.asarray(mesh.depths_m, dtype=float)
    edges = np.r_[z[0], 0.5 * (z[:-1] + z[1:]), z[-1]]
    return np.diff(edges)


def _pile_self_weight_nodal_kn(case: AnalysisInput, mesh: PileMesh, load_factor: float = 1.0) -> FloatArray:
    """Return factored pile self-weight as compressive nodal body loads [kN]."""
    if not case.vertical_loads.include_pile_self_weight:
        return np.zeros(mesh.node_count, dtype=float)
    trib = _tributary_lengths(mesh)
    line_weight = (
        case.vertical_loads.concrete_unit_weight_kn_m3
        * case.pile.cross_section_area_m2
        * case.vertical_loads.self_weight_factor
        * load_factor
    )
    return np.asarray(line_weight * trib, dtype=float)


def _uk_factors(case: AnalysisInput) -> tuple[float, float, float]:
    a = case.axial_design
    if a.resistance_set == "R1":
        return 1.0, 1.0, 1.0
    # UK NA R4 values used by Oasys-style pile design.  The lower SLS-verified
    # factors are included because Pile exposes this distinction.
    if a.pile_type == "driven":
        return (1.3, 1.5, 1.7) if a.sls_verified else (1.5, 1.7, 2.0)
    # bored and CFA
    return (1.4, 1.7, 1.7) if a.sls_verified else (1.6, 2.0, 2.0)


def _design_capacities(case: AnalysisInput, qs_c: float, qb: float, qs_t: float) -> tuple[float, float, str]:
    a = case.axial_design
    if a.capacity_approach == "ultimate":
        return qs_c + qb, qs_t, "Ultimate"
    if a.capacity_approach == "working_load":
        comp = min(
            (qs_c + qb) / a.global_factor_compression,
            qs_c / a.shaft_factor_compression + qb / a.base_factor_compression,
        )
        tens = qs_t / a.shaft_factor_tension
        return comp, tens, "Working load"
    if a.capacity_approach == "design_resistance":
        comp = (qs_c / a.shaft_factor_compression + qb / a.base_factor_compression) / a.model_factor
        tens = qs_t / (a.shaft_factor_tension * a.model_factor_tension)
        return comp, tens, "Design resistance"
    # EC7 UK code-based
    gs, gb, gt = _uk_factors(case)
    comp = (qs_c / gs + qb / gb) / a.model_factor
    tens = qs_t / (gt * a.model_factor_tension)
    return comp, tens, f"EC7 UK {a.resistance_set}"


@lru_cache(maxsize=2048)
def scheduled_axial(level_key, pile, soil, groundwater, a):
    """Static ALP t-z and toe limits, independent of action and load step."""
    case = SimpleNamespace(pile=pile, soil=soil, groundwater=groundwater, axial_design=a)
    levels = np.asarray(level_key)
    mesh = PileMesh(levels, pile.head_level_m-levels)
    levels = np.asarray(mesh.levels_m, dtype=float)
    trib = _tributary_lengths(mesh)
    perimeter = math.pi * case.pile.diameter_m
    qs = np.array(
        [
            0.0
            if float(level) > case.soil.top_level_m
            else _layer_shaft_stress(
                case, case.soil.layer_at_level(float(level)), float(level)
            )
            for level in levels
        ],
        dtype=float,
    )
    shaft_limit_c = qs * perimeter * trib
    shaft_limit_t = shaft_limit_c * a.tension_shaft_factor
    qb_kpa = _base_stress(case)
    base_limit = qb_kpa * case.pile.cross_section_area_m2
    total_qsc = float(shaft_limit_c.sum())
    total_qst = float(shaft_limit_t.sum())
    ultimate_c = total_qsc + base_limit
    ultimate_t = total_qst
    design_c, design_t, label = _design_capacities(
        case, total_qsc, base_limit, total_qst
    )

    layer_rows = []
    for layer in case.soil.layers:
        # Assign each nodal tributary to the same layer used to calculate its
        # resistance.  This prevents interface nodes appearing in two summaries.
        mask = np.array(
            [
                float(level) <= case.soil.top_level_m
                and case.soil.layer_at_level(float(level)) is layer
                for level in levels
            ]
        )
        layer_rows.append(
            AxialLayerCapacity(
                layer.name,
                layer.top_level_m,
                layer.bottom_level_m,
                float(shaft_limit_c[mask].sum()),
                float(shaft_limit_t[mask].sum()),
            )
        )

    for array in (trib, shaft_limit_c, shaft_limit_t):
        array.setflags(write=False)
    return (trib, perimeter, shaft_limit_c, shaft_limit_t, base_limit, total_qsc, total_qst,
            ultimate_c, ultimate_t, design_c, design_t, label, tuple(layer_rows))


def solve_axial(case: AnalysisInput, mesh: PileMesh, load_factor: float = 1.0) -> AxialResult:
    """Solve axial load transfer with a monotonic active-set method.

    Compression is positive.  Shaft springs are elastic-perfectly-plastic with
    separate compression and tension limits; the toe spring acts only in
    compression.  For a monotonic head-load step a yielded spring stays yielded,
    so the active set can only grow.  This avoids the line-search failures that
    occurred when a generic smooth optimiser was used on the kinked t-z/q-z law.
    """
    if not case.axial_design.enabled:
        n_head = case.vertical_loads.axial_force_kn * load_factor
        body = _pile_self_weight_nodal_kn(case, mesh, load_factor)
        # With no t-z/q-z model, the exact prismatic self-weight profile is
        # N(z)=N_head+w*z.  This keeps the pile-head section equal to the
        # applied head action while accumulating gravity continuously with depth.
        total_body = float(body.sum())
        if case.pile.length_m > 0.0:
            line_weight = total_body / case.pile.length_m
            axial_profile = n_head + line_weight * np.asarray(mesh.depths_m, dtype=float)
        else:
            axial_profile = np.full(mesh.node_count, n_head, dtype=float)
        count = mesh.node_count
        return AxialResult(
            displacement_m=np.zeros(count),
            axial_force_kn=axial_profile,
            shaft_stress_kpa=np.zeros(count),
            shaft_force_kn=np.zeros(count),
            toe_force_kn=float(axial_profile[-1]),
            toe_pressure_kpa=float(axial_profile[-1] / case.pile.cross_section_area_m2),
            ultimate_shaft_compression_kn=0.0,
            ultimate_shaft_tension_kn=0.0,
            ultimate_base_compression_kn=0.0,
            ultimate_compression_kn=float("inf"),
            ultimate_tension_kn=float("inf"),
            design_compression_kn=float("inf"),
            design_tension_kn=float("inf"),
            utilisation=0.0,
            capacity_label="Axial geotechnical analysis disabled",
            layer_capacities=(),
        )

    a = case.axial_design
    (trib, perimeter, shaft_limit_c, shaft_limit_t, base_limit, total_qsc, total_qst,
     ultimate_c, ultimate_t, design_c, design_t, label, layer_rows) = scheduled_axial(
        tuple(mesh.levels_m), case.pile, case.soil, case.groundwater, a)
    head = case.vertical_loads.axial_force_kn * load_factor
    body_load = _pile_self_weight_nodal_kn(case, mesh, load_factor)
    resultant = float(head + body_load.sum())
    capacity = ultimate_c if resultant >= 0.0 else ultimate_t
    direction_name = "compression" if resultant >= 0.0 else "tension"
    capacity_tol = max(1.0e-8, 1.0e-9 * max(1.0, capacity))
    if abs(resultant) > capacity + capacity_tol:
        design_capacity = design_c if resultant >= 0.0 else design_t
        shaft_capacity = total_qsc if resultant >= 0.0 else total_qst
        raise AxialCapacityError(
            direction_name,
            abs(resultant),
            capacity,
            design_capacity_kn=design_capacity,
            shaft_capacity_kn=shaft_capacity,
            base_capacity_kn=base_limit if resultant >= 0.0 else 0.0,
            capacity_label=label,
        )

    node_count = mesh.node_count
    ea = (
        case.materials.concrete.elastic_modulus_mpa
        * 1000.0
        * case.pile.cross_section_area_m2
    )
    pile_stiffness = np.zeros((node_count, node_count), dtype=float)
    for index, length in enumerate(mesh.element_lengths_m):
        stiffness = ea / float(length)
        pile_stiffness[index, index] += stiffness
        pile_stiffness[index, index + 1] -= stiffness
        pile_stiffness[index + 1, index] -= stiffness
        pile_stiffness[index + 1, index + 1] += stiffness

    shaft_stiffness = np.divide(
        shaft_limit_c,
        a.shaft_mobilisation_m,
        out=np.zeros_like(shaft_limit_c),
        where=shaft_limit_c > 0.0,
    )
    toe_stiffness = (
        base_limit / a.base_mobilisation_m if base_limit > 0.0 else 0.0
    )
    applied = body_load.copy()
    applied[0] += head

    # shaft_state: -1 = tension yield, 0 = elastic/no spring, +1 = compression yield.
    shaft_state = np.zeros(node_count, dtype=np.int8)
    has_shaft = shaft_stiffness > 0.0
    toe_state = np.int8(0 if resultant >= 0.0 and toe_stiffness > 0.0 else -1)
    force_tol = max(1.0e-6, 1.0e-8 * max(1.0, abs(resultant), capacity))
    displacement = np.zeros(node_count, dtype=float)

    # At most every shaft spring plus the toe can newly yield once.
    for _ in range(node_count + 3):
        tangent = pile_stiffness.copy()
        fixed_resistance = np.zeros(node_count, dtype=float)

        elastic = (shaft_state == 0) & has_shaft
        indices = np.flatnonzero(elastic)
        tangent[indices, indices] += shaft_stiffness[elastic]
        fixed_resistance[shaft_state == 1] += shaft_limit_c[shaft_state == 1]
        fixed_resistance[shaft_state == -1] -= shaft_limit_t[shaft_state == -1]

        if toe_state == 0:
            tangent[-1, -1] += toe_stiffness
        elif toe_state == 1:
            fixed_resistance[-1] += base_limit

        rhs = applied - fixed_resistance
        try:
            displacement = np.linalg.solve(tangent, rhs)
        except np.linalg.LinAlgError:
            # At exact ultimate capacity every resistance component can be plastic,
            # leaving an arbitrary rigid axial translation.  The least-squares
            # solution supplies the compatible pile strain field; a rigid shift is
            # then added so the assumed plastic states are kinematically admissible.
            displacement, *_ = np.linalg.lstsq(tangent, rhs, rcond=None)
            displacement = np.asarray(displacement, dtype=float)

            if resultant >= 0.0:
                shifts = []
                yielded = shaft_state == 1
                if np.any(yielded):
                    thresholds = np.divide(
                        shaft_limit_c[yielded],
                        shaft_stiffness[yielded],
                        out=np.zeros(np.count_nonzero(yielded)),
                        where=shaft_stiffness[yielded] > 0.0,
                    )
                    shifts.extend((thresholds - displacement[yielded]).tolist())
                if toe_state == 1 and toe_stiffness > 0.0:
                    shifts.append(base_limit / toe_stiffness - displacement[-1])
                if shifts:
                    displacement += max(0.0, max(shifts)) + 1.0e-10
            else:
                yielded = shaft_state == -1
                if np.any(yielded):
                    thresholds = -np.divide(
                        shaft_limit_t[yielded],
                        shaft_stiffness[yielded],
                        out=np.zeros(np.count_nonzero(yielded)),
                        where=shaft_stiffness[yielded] > 0.0,
                    )
                    shift = min(0.0, float(np.min(thresholds - displacement[yielded])))
                    displacement += shift - 1.0e-10

        trial = shaft_stiffness * displacement
        newly_compression = elastic & (trial > shaft_limit_c + force_tol)
        newly_tension = elastic & (trial < -shaft_limit_t - force_tol)
        changed = bool(np.any(newly_compression) or np.any(newly_tension))
        shaft_state[newly_compression] = 1
        shaft_state[newly_tension] = -1

        if toe_state == 0 and toe_stiffness * displacement[-1] > base_limit + force_tol:
            toe_state = np.int8(1)
            changed = True
        elif toe_state == 0 and displacement[-1] < -1.0e-12:
            # A compression-only toe cannot resist uplift.
            toe_state = np.int8(-1)
            changed = True

        if not changed:
            break
    else:
        raise AxialConvergenceError(
            "axial active-set solver did not stabilise; this is a numerical "
            "classification error rather than an optimiser line-search failure"
        )

    shaft_force = np.zeros(node_count, dtype=float)
    elastic = (shaft_state == 0) & has_shaft
    shaft_force[elastic] = shaft_stiffness[elastic] * displacement[elastic]
    shaft_force[shaft_state == 1] = shaft_limit_c[shaft_state == 1]
    shaft_force[shaft_state == -1] = -shaft_limit_t[shaft_state == -1]

    if toe_state == -1 or toe_stiffness <= 0.0:
        toe_force = 0.0
    elif toe_state == 1:
        toe_force = float(base_limit)
    else:
        toe_force = float(max(0.0, toe_stiffness * displacement[-1]))

    soil_force = shaft_force.copy()
    soil_force[-1] += toe_force
    residual = pile_stiffness @ displacement + soil_force - applied
    max_residual = float(np.max(np.abs(residual)))
    residual_limit = max(1.0e-4, 1.0e-7 * max(1.0, abs(resultant)))
    if max_residual > residual_limit:
        raise AxialConvergenceError(
            "axial active-set equilibrium audit failed: maximum nodal residual "
            f"{max_residual:.6g} kN"
        )

    shaft_stress = np.divide(
        shaft_force,
        perimeter * trib,
        out=np.zeros(node_count, dtype=float),
        where=trib > 0.0,
    )
    element_axial = (
        ea
        * (displacement[:-1] - displacement[1:])
        / np.asarray(mesh.element_lengths_m)
    )
    axial_force = np.empty(node_count, dtype=float)
    if len(element_axial):
        # At the pile head report the actual applied head section force.
        # Interior nodes use the average of adjacent element forces; the toe
        # uses the final element force immediately above the toe.
        axial_force[0] = head
        axial_force[-1] = element_axial[-1]
        if node_count > 2:
            axial_force[1:-1] = 0.5 * (element_axial[:-1] + element_axial[1:])
    else:
        axial_force[:] = resultant

    design_capacity = design_c if resultant >= 0.0 else design_t
    utilisation = abs(resultant) / design_capacity if design_capacity > 0.0 else float("inf")
    return AxialResult(
        displacement_m=displacement,
        axial_force_kn=axial_force,
        shaft_stress_kpa=shaft_stress,
        shaft_force_kn=shaft_force,
        toe_force_kn=float(toe_force),
        toe_pressure_kpa=float(toe_force / case.pile.cross_section_area_m2),
        ultimate_shaft_compression_kn=total_qsc,
        ultimate_shaft_tension_kn=total_qst,
        ultimate_base_compression_kn=float(base_limit),
        ultimate_compression_kn=float(ultimate_c),
        ultimate_tension_kn=float(ultimate_t),
        design_compression_kn=float(design_c),
        design_tension_kn=float(design_t),
        utilisation=float(utilisation),
        capacity_label=label,
        layer_capacities=tuple(layer_rows),
    )

