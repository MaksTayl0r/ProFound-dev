"""Nonlinear beam-on-Winkler-springs analysis engine.

The solver uses an active set for symmetric elastic-perfectly-plastic soil
springs.  Elastic components contribute their tangent stiffness; yielded
components contribute their signed limiting force.  Prescribed displacement
and rotation controls are imposed exactly by stiffness-matrix partitioning.
"""

from __future__ import annotations

import math
from contextlib import suppress
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar

from .axial import solve_axial
from .finite_element import (
    assemble_global_stiffness,
    element_end_forces,
    moment_field_loads,
    solve_partitioned,
)
from .mesh import PileMesh, build_mesh
from .models import AnalysisInput
from .results import (
    AnalysisDiagnostics,
    AnalysisResult,
    HeadRestraintResult,
    NodeResults,
    RestraintCheck,
    SoilComponentResult,
)
from .soil import SoilSpringSystem, build_soil_springs

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


class AnalysisError(RuntimeError):
    """Base class for failures that prevent a defensible static solution."""


class NonConvergenceError(AnalysisError):
    """Raised when the nonlinear constitutive solve does not converge."""


class CollapseError(AnalysisError):
    """Raised when yielded support leaves no stable static equilibrium."""


@dataclass(frozen=True)
class _Actions:
    applied: FloatArray
    prescribed: dict[int, float]


@dataclass(frozen=True)
class _NonlinearSolution:
    displacement: FloatArray
    component_states: IntArray
    component_resistance_kn: FloatArray
    iterations: int
    active_set_changes: int
    relative_residual: float
    absolute_residual_kn: float
    constitutive_error_kn: float
    prescribed_error: float
    condition_number: float
    applied: FloatArray
    prescribed: dict[int, float]
    beam_stiffness: FloatArray
    restraint_diagonal: FloatArray
    second_order_direction: int = 0
    second_order_iterations: int = 0
    moment_field_relative_error: float = 0.0
    load_step_history: tuple[dict, ...] = ()


@dataclass(frozen=True)
class _CoreResult:
    result: AnalysisResult
    mesh: PileMesh
    solution: _NonlinearSolution


def _assemble_actions(
    case: AnalysisInput, mesh: PileMesh, eccentricity_direction: int = 1
) -> _Actions:
    """Map level-based force/displacement controls to interleaved nodal DOFs."""

    applied = np.zeros(2 * mesh.node_count, dtype=float)
    prescribed: dict[int, float] = {}
    tolerance = max(case.general.convergence_tolerance, 1.0e-12)

    def prescribe(dof: int, value: float, label: str) -> None:
        if dof in prescribed and not math.isclose(
            prescribed[dof], value, rel_tol=0.0, abs_tol=tolerance
        ):
            raise ValueError(
                f"conflicting prescribed {label} values at node {dof // 2 + 1}: "
                f"{prescribed[dof]:g} and {value:g}"
            )
        prescribed[dof] = float(value)

    for load in case.loads:
        node = mesh.index_at_level(load.level_m)
        lateral_dof = 2 * node
        rotational_dof = lateral_dof + 1
        action_factor = load.uls_factor(case.vertical_loads)
        if load.lateral_force_kn is not None:
            applied[lateral_dof] += action_factor * load.lateral_force_kn
        else:
            assert load.lateral_displacement_m is not None
            prescribe(lateral_dof, load.lateral_displacement_m, "lateral displacement")
        if load.moment_kn_m is not None:
            applied[rotational_dof] += action_factor * load.moment_kn_m
        else:
            assert load.rotation_rad is not None
            prescribe(rotational_dof, load.rotation_rad, "rotation")
    applied[1] += (
        eccentricity_direction
        * case.vertical_loads.axial_force_kn
        * case.vertical_loads.eccentricity_m
    )
    return _Actions(applied=applied, prescribed=prescribed)


def _restraint_diagonal(
    case: AnalysisInput, mesh: PileMesh, head_stiffness_kn_m_per_rad: float
) -> FloatArray:
    diagonal = np.zeros(2 * mesh.node_count, dtype=float)
    for restraint in case.restraints:
        node = mesh.index_at_level(restraint.level_m)
        diagonal[2 * node] += restraint.lateral_stiffness_kn_per_m
        diagonal[2 * node + 1] += restraint.rotational_stiffness_kn_m_per_rad
    diagonal[1] += head_stiffness_kn_m_per_rad
    return diagonal


def _component_arrays(
    soil_springs: SoilSpringSystem,
) -> tuple[IntArray, FloatArray, FloatArray]:
    components = soil_springs.components
    nodes = np.asarray([item.node_index for item in components], dtype=np.intp)
    stiffness = np.asarray([item.stiffness_kn_per_m for item in components], dtype=float)
    limit = np.asarray([item.plastic_limit_kn for item in components], dtype=float)
    return nodes, stiffness, limit


def _classify_components(
    elastic_trial_kn: FloatArray,
    plastic_limit_kn: FloatArray,
    previous: IntArray,
    tolerance: float,
) -> IntArray:
    """Update the active set while retaining a narrow band to prevent chatter."""

    yield_tolerance = tolerance * np.maximum(plastic_limit_kn, 1.0)
    updated = np.zeros_like(previous)
    strongly_positive = elastic_trial_kn > plastic_limit_kn + yield_tolerance
    strongly_negative = elastic_trial_kn < -plastic_limit_kn - yield_tolerance
    updated[strongly_positive] = 1
    updated[strongly_negative] = -1

    retain_positive = (
        (previous == 1)
        & ~strongly_negative
        & (elastic_trial_kn >= plastic_limit_kn - yield_tolerance)
    )
    retain_negative = (
        (previous == -1)
        & ~strongly_positive
        & (elastic_trial_kn <= -plastic_limit_kn + yield_tolerance)
    )
    updated[retain_positive] = 1
    updated[retain_negative] = -1
    return updated


def _scaled_condition_number(
    tangent: FloatArray, prescribed: dict[int, float], characteristic_length_m: float
) -> float:
    free_mask = np.ones(tangent.shape[0], dtype=bool)
    if prescribed:
        free_mask[np.fromiter(prescribed, dtype=np.intp)] = False
    free = np.flatnonzero(free_mask)
    if free.size == 0:
        return 1.0
    transform = np.ones(tangent.shape[0], dtype=float)
    transform[1::2] = 1.0 / characteristic_length_m
    free_transform = transform[free]
    scaled = tangent[np.ix_(free, free)] * np.outer(free_transform, free_transform)
    try:
        return float(np.linalg.cond(scaled))
    except np.linalg.LinAlgError:
        return float("inf")


def _residual_metrics(
    residual: FloatArray,
    applied: FloatArray,
    prescribed: dict[int, float],
    characteristic_length_m: float,
) -> tuple[float, float]:
    free_mask = np.ones(residual.size, dtype=bool)
    if prescribed:
        free_mask[np.fromiter(prescribed, dtype=np.intp)] = False
    equivalent_residual = residual.copy()
    equivalent_load = applied.copy()
    equivalent_residual[1::2] /= characteristic_length_m
    equivalent_load[1::2] /= characteristic_length_m
    absolute = (
        float(np.max(np.abs(equivalent_residual[free_mask]))) if np.any(free_mask) else 0.0
    )
    scale = max(
        1.0,
        float(np.max(np.abs(equivalent_load))),
        float(np.sum(np.abs(equivalent_load))),
    )
    return absolute / scale, absolute


def _spring_resistance(
    displacement: FloatArray,
    component_nodes: IntArray,
    component_stiffness: FloatArray,
    component_limits: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    trial = component_stiffness * displacement[2 * component_nodes]
    return trial, np.clip(trial, -component_limits, component_limits)


def _transfer_free_head_actions(actions: FloatArray, length_m: float) -> FloatArray:
    """Condense a free, unsupported head node into the node immediately below."""

    transferred = actions[2:].copy()
    transferred[0] += actions[0]
    transferred[1] += actions[1] - length_m * actions[0]
    return transferred


def _recover_free_head_displacement(
    displacement: FloatArray,
    head_actions: FloatArray,
    length_m: float,
    flexural_rigidity_kn_m2: float,
) -> None:
    """Recover the eliminated head DOFs from exact beam flexibility."""

    force = head_actions[0]
    moment = head_actions[1]
    displacement[0] = (
        displacement[2]
        - length_m * displacement[3]
        + length_m**3 * force / (3.0 * flexural_rigidity_kn_m2)
        - length_m**2 * moment / (2.0 * flexural_rigidity_kn_m2)
    )
    displacement[1] = (
        displacement[3]
        - length_m**2 * force / (2.0 * flexural_rigidity_kn_m2)
        + length_m * moment / flexural_rigidity_kn_m2
    )


def _energy_fallback(
    base_stiffness: FloatArray,
    applied: FloatArray,
    prescribed: dict[int, float],
    component_nodes: IntArray,
    component_stiffness: FloatArray,
    component_limits: FloatArray,
    initial_displacement: FloatArray,
    max_iterations: int,
) -> tuple[FloatArray, int]:
    """Minimise the convex capped-spring potential if an active set cycles."""

    fixed = np.asarray(sorted(prescribed), dtype=np.intp)
    free_mask = np.ones(applied.size, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    fixed_values = np.asarray([prescribed[index] for index in fixed], dtype=float)
    if free.size == 0:
        result = np.zeros_like(applied)
        result[fixed] = fixed_values
        return result, 0

    def objective(free_values: FloatArray) -> tuple[float, FloatArray]:
        displacement = np.zeros_like(applied)
        displacement[free] = free_values
        displacement[fixed] = fixed_values
        y = displacement[2 * component_nodes]
        absolute_y = np.abs(y)
        yield_displacement = np.divide(
            component_limits,
            component_stiffness,
            out=np.zeros_like(component_limits),
            where=component_stiffness > 0.0,
        )
        elastic = absolute_y <= yield_displacement
        spring_energy = np.where(
            elastic,
            0.5 * component_stiffness * y**2,
            component_limits * absolute_y
            - 0.5
            * np.divide(
                component_limits**2,
                component_stiffness,
                out=np.zeros_like(component_limits),
                where=component_stiffness > 0.0,
            ),
        )
        _, resistance = _spring_resistance(
            displacement, component_nodes, component_stiffness, component_limits
        )
        gradient = base_stiffness @ displacement - applied
        np.add.at(gradient, 2 * component_nodes, resistance)
        energy = (
            0.5 * float(displacement @ base_stiffness @ displacement)
            - float(applied @ displacement)
            + float(np.sum(spring_energy))
        )
        return energy, gradient[free]

    optimization = minimize(
        objective,
        initial_displacement[free],
        method="L-BFGS-B",
        jac=True,
        # ``max_iterations`` is the unused portion of the user-specified
        # nonlinear iteration budget.  It must remain a hard limit rather than
        # being silently expanded merely because the active set cycled.
        options={"maxiter": max_iterations, "ftol": 1.0e-14, "gtol": 1.0e-10},
    )
    if not np.all(np.isfinite(optimization.x)):
        raise CollapseError("no stable static equilibrium after soil yielding")
    displacement = np.zeros_like(applied)
    displacement[free] = optimization.x
    displacement[fixed] = fixed_values
    return displacement, int(optimization.nit)


def _element_flexural_rigidity(
    case: AnalysisInput, mesh: PileMesh, override: float | FloatArray | None
) -> FloatArray:
    """Return one positive EI value per beam element."""
    raw = case.pile_flexural_rigidity_kn_m2 if override is None else override
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 0:
        out = np.full(len(mesh.element_lengths_m), float(arr), dtype=float)
    elif arr.shape == (len(mesh.element_lengths_m),):
        out = arr.astype(float, copy=False)
    else:
        raise ValueError("flexural_rigidity override must be scalar or one value per element")
    if np.any(~np.isfinite(out)) or np.any(out <= 0.0):
        raise ValueError("all flexural-rigidity values must be finite and positive")
    return out


def _solve_lateral(
    case: AnalysisInput,
    mesh: PileMesh,
    soil_springs: SoilSpringSystem,
    head_stiffness_kn_m_per_rad: float,
    field_loads: FloatArray | None = None,
    eccentricity_direction: int = 1,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> _NonlinearSolution:
    """Solve one fixed-head-stiffness case to constitutive equilibrium."""

    actions = _assemble_actions(case, mesh, eccentricity_direction)
    if field_loads is not None:
        actions = replace(actions, applied=actions.applied + field_loads)
    flexural_rigidity = _element_flexural_rigidity(case, mesh, flexural_rigidity_kn_m2)
    beam = assemble_global_stiffness(mesh.depths_m, flexural_rigidity)
    restraint_diagonal = _restraint_diagonal(case, mesh, head_stiffness_kn_m_per_rad)
    base = beam + np.diag(restraint_diagonal)
    component_nodes, component_stiffness, component_limits = _component_arrays(soil_springs)
    # A soil-free, unrestrained head node is statically condensed.  This is
    # algebraically exact and avoids subtracting enormous L^-3 beam terms when
    # the head lies only millimetres above the first mandatory ground level.
    condense_free_head = (
        mesh.node_count > 2
        and not np.any(component_nodes == 0)
        and restraint_diagonal[0] == 0.0
        and restraint_diagonal[1] == 0.0
        and 0 not in actions.prescribed
        and 1 not in actions.prescribed
    )
    head_length = float(mesh.element_lengths_m[0])
    reduced_prescribed = {
        dof - 2: value for dof, value in actions.prescribed.items() if dof >= 2
    }
    if condense_free_head:
        reduced_beam = assemble_global_stiffness(
            mesh.depths_m[1:] - mesh.depths_m[1], flexural_rigidity[1:]
        )
        reduced_base = reduced_beam + np.diag(restraint_diagonal[2:])
        reduced_actions = _transfer_free_head_actions(actions.applied, head_length)
    else:
        reduced_base = np.empty((0, 0), dtype=float)
        reduced_actions = np.empty(0, dtype=float)
    states = np.zeros(component_nodes.size, dtype=np.intp)
    displacement = np.zeros(2 * mesh.node_count, dtype=float)
    active_set_changes = 0
    seen_states: set[bytes] = set()
    tangent = base.copy()
    used_fallback = False
    fallback_budget = 0
    reduced_tangent = np.empty((0, 0), dtype=float)

    iteration = 0
    for iteration_count in range(1, case.general.max_iterations + 1):
        iteration = iteration_count
        tangent = base.copy()
        elastic = states == 0
        np.add.at(
            tangent,
            (2 * component_nodes[elastic], 2 * component_nodes[elastic]),
            component_stiffness[elastic],
        )
        fixed_resistance = np.zeros_like(actions.applied)
        plastic = ~elastic
        np.add.at(
            fixed_resistance,
            2 * component_nodes[plastic],
            states[plastic] * component_limits[plastic],
        )
        effective_load = actions.applied - fixed_resistance
        try:
            if condense_free_head:
                reduced_tangent = reduced_base.copy()
                np.add.at(
                    reduced_tangent,
                    (
                        2 * (component_nodes[elastic] - 1),
                        2 * (component_nodes[elastic] - 1),
                    ),
                    component_stiffness[elastic],
                )
                reduced_effective_load = reduced_actions.copy()
                np.add.at(
                    reduced_effective_load,
                    2 * (component_nodes[plastic] - 1),
                    -states[plastic] * component_limits[plastic],
                )
                linear = solve_partitioned(
                    reduced_tangent, reduced_effective_load, reduced_prescribed
                )
            else:
                linear = solve_partitioned(tangent, effective_load, actions.prescribed)
        except np.linalg.LinAlgError as exc:
            raise CollapseError(
                "the tangent stiffness is singular after soil yielding; "
                "the applied controls have no stable static equilibrium"
            ) from exc
        if condense_free_head:
            displacement[2:] = linear.displacements
            _recover_free_head_displacement(
                displacement,
                actions.applied[:2],
                head_length,
                float(flexural_rigidity[0]),
            )
        else:
            displacement = linear.displacements
        elastic_trial, actual_resistance = _spring_resistance(
            displacement, component_nodes, component_stiffness, component_limits
        )
        updated = _classify_components(
            elastic_trial,
            component_limits,
            states,
            case.general.convergence_tolerance,
        )
        changes = int(np.count_nonzero(updated != states))
        active_set_changes += changes
        if changes == 0:
            break
        signature = updated.tobytes()
        if signature in seen_states:
            used_fallback = True
            fallback_budget = case.general.max_iterations - iteration_count
            if fallback_budget <= 0:
                raise NonConvergenceError(
                    "nonlinear active set did not converge within "
                    f"max_iterations={case.general.max_iterations}"
                )
            states = updated
            break
        seen_states.add(signature)
        states = updated
    else:
        raise NonConvergenceError(
            "nonlinear active set did not converge within "
            f"max_iterations={case.general.max_iterations}"
        )

    if used_fallback:
        if condense_free_head:
            reduced_displacement, fallback_iterations = _energy_fallback(
                reduced_base,
                reduced_actions,
                reduced_prescribed,
                component_nodes - 1,
                component_stiffness,
                component_limits,
                displacement[2:],
                fallback_budget,
            )
            displacement[2:] = reduced_displacement
            _recover_free_head_displacement(
                displacement,
                actions.applied[:2],
                head_length,
                float(flexural_rigidity[0]),
            )
        else:
            displacement, fallback_iterations = _energy_fallback(
                base,
                actions.applied,
                actions.prescribed,
                component_nodes,
                component_stiffness,
                component_limits,
                displacement,
                fallback_budget,
            )
        iteration += fallback_iterations
        elastic_trial, actual_resistance = _spring_resistance(
            displacement, component_nodes, component_stiffness, component_limits
        )
        states = np.where(
            elastic_trial > component_limits,
            1,
            np.where(elastic_trial < -component_limits, -1, 0),
        ).astype(np.intp)
        tangent = base.copy()
        elastic = states == 0
        np.add.at(
            tangent,
            (2 * component_nodes[elastic], 2 * component_nodes[elastic]),
            component_stiffness[elastic],
        )
        if condense_free_head:
            reduced_tangent = reduced_base.copy()
            np.add.at(
                reduced_tangent,
                (
                    2 * (component_nodes[elastic] - 1),
                    2 * (component_nodes[elastic] - 1),
                ),
                component_stiffness[elastic],
            )

    # Recompute exact clipped reactions and audit the actual nonlinear equation,
    # rather than trusting only the piecewise-linear trial that produced it.
    elastic_trial, actual_resistance = _spring_resistance(
        displacement, component_nodes, component_stiffness, component_limits
    )
    # Multiply by the assembled tangent in one operation to avoid needless
    # cancellation when a very short beam element makes beam terms many orders
    # of magnitude larger than the soil terms.  The correction then replaces
    # the tangent's elastic spring contribution with the exact clipped law and
    # adds the force carried by plastic components.
    tangent_component_resistance = np.where(states == 0, elastic_trial, 0.0)
    if condense_free_head:
        internal = reduced_tangent @ displacement[2:]
        np.add.at(
            internal,
            2 * (component_nodes - 1),
            actual_resistance - tangent_component_resistance,
        )
        residual = np.zeros_like(actions.applied)
        residual[2:] = internal - reduced_actions
    else:
        internal = tangent @ displacement
        np.add.at(
            internal,
            2 * component_nodes,
            actual_resistance - tangent_component_resistance,
        )
        residual = internal - actions.applied
    relative_residual, absolute_residual = _residual_metrics(
        residual, actions.applied, actions.prescribed, case.pile.length_m
    )
    assembled_component = np.where(states == 0, elastic_trial, states * component_limits)
    constitutive_error = (
        float(np.max(np.abs(assembled_component - actual_resistance))) if states.size else 0.0
    )
    prescribed_error = max(
        (abs(displacement[dof] - value) for dof, value in actions.prescribed.items()),
        default=0.0,
    )
    tolerance = max(case.general.convergence_tolerance, 1.0e-10)
    resistance_scale = max(1.0, float(np.max(component_limits, initial=0.0)))
    if (
        relative_residual > tolerance
        or constitutive_error / resistance_scale > tolerance
        or prescribed_error > tolerance
    ):
        raise NonConvergenceError(
            "nonlinear solution failed its residual audit "
            f"(relative equilibrium error {relative_residual:.3e})"
        )
    if condense_free_head:
        condition_number = _scaled_condition_number(
            reduced_tangent, reduced_prescribed, case.pile.length_m
        )
    else:
        condition_number = _scaled_condition_number(
            tangent, actions.prescribed, case.pile.length_m
        )
    return _NonlinearSolution(
        displacement=displacement,
        component_states=states,
        component_resistance_kn=actual_resistance,
        iterations=int(iteration),
        active_set_changes=active_set_changes,
        relative_residual=relative_residual,
        absolute_residual_kn=absolute_residual,
        constitutive_error_kn=constitutive_error,
        prescribed_error=prescribed_error,
        condition_number=condition_number,
        applied=actions.applied,
        prescribed=actions.prescribed,
        beam_stiffness=beam,
        restraint_diagonal=restraint_diagonal,
    )


def _solve_nonlinear(
    case: AnalysisInput,
    mesh: PileMesh,
    soil_springs: SoilSpringSystem,
    head_stiffness_kn_m_per_rad: float,
    direction: int = 0,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> _NonlinearSolution:
    """Equilibrate each axial step with the signed continuous N*y moment field.

    Full lateral controls are applied first. N and N*e are then ramped together.
    Every outer iteration solves the capped soil springs to equilibrium; the
    moment field is recomputed from the resulting displacement, not accumulated.
    """
    axial = case.vertical_loads.axial_force_kn
    has_self_weight = (
        case.vertical_loads.include_pile_self_weight
        and case.vertical_loads.self_weight_factor > 0.0
        and case.vertical_loads.concrete_unit_weight_kn_m3 > 0.0
    )
    if direction == 0 or (axial == 0.0 and not has_self_weight):
        return _solve_lateral(
            case, mesh, soil_springs, head_stiffness_kn_m_per_rad,
            flexural_rigidity_kn_m2=flexural_rigidity_kn_m2,
        )
    initial_case = replace(
        case,
        vertical_loads=replace(
            case.vertical_loads,
            axial_force_kn=0.0,
            min_axial_compressive_load_kn=0.0,
            max_axial_compressive_load_kn=0.0,
        ),
    )
    solution = _solve_lateral(initial_case, mesh, soil_springs, head_stiffness_kn_m_per_rad, flexural_rigidity_kn_m2=flexural_rigidity_kn_m2)
    iterations = solution.iterations
    active_changes = solution.active_set_changes
    outer_iterations = 0
    history = []
    tolerance = max(case.general.convergence_tolerance, 1.0e-10)
    for step in range(1, case.vertical_loads.load_increments + 1):
        factor = step / case.vertical_loads.load_increments
        step_axial = factor * axial
        step_case = replace(
            case,
            vertical_loads=replace(
                case.vertical_loads,
                axial_force_kn=step_axial,
                min_axial_compressive_load_kn=step_axial,
                max_axial_compressive_load_kn=step_axial,
                # Continuation ramps permanent pile self-weight together with
                # the selected design action case.  The final step recovers
                # the complete factored body load.
                self_weight_factor=factor * case.vertical_loads.self_weight_factor,
            ),
        )
        axial_result = solve_axial(step_case, mesh)
        axial_profile = axial_result.axial_force_kn
        external_actions = _assemble_actions(step_case, mesh, direction)
        previous = solution.displacement.copy()
        for outer in range(1, case.general.max_iterations + 1):
            field = direction * axial_profile * previous[::2]
            loads = moment_field_loads(mesh.depths_m, field)
            solution = _solve_lateral(
                step_case,
                mesh,
                soil_springs,
                head_stiffness_kn_m_per_rad,
                loads,
                eccentricity_direction=direction,
                flexural_rigidity_kn_m2=flexural_rigidity_kn_m2,
            )
            iterations += solution.iterations
            active_changes += solution.active_set_changes
            outer_iterations += 1
            updated_field = direction * axial_profile * solution.displacement[::2]
            field_error = float(np.max(np.abs(updated_field - field))) / max(
                1.0, float(np.max(np.abs(updated_field)))
            )
            displacement_error = float(np.max(np.abs(solution.displacement - previous))) / max(
                1.0e-6, float(np.max(np.abs(solution.displacement)))
            )
            # Audit the UPDATED field, including free-DOF force equilibrium.
            updated_loads = moment_field_loads(mesh.depths_m, updated_field)
            actual_applied = external_actions.applied + updated_loads
            component_nodes, _, _ = _component_arrays(soil_springs)
            residual = (
                solution.beam_stiffness @ solution.displacement
                + solution.restraint_diagonal * solution.displacement
                - actual_applied
            )
            np.add.at(residual, 2 * component_nodes, solution.component_resistance_kn)
            relative, absolute = _residual_metrics(
                residual, external_actions.applied, solution.prescribed, case.pile.length_m
            )
            if max(field_error, displacement_error, relative) <= tolerance:
                solution = replace(
                    solution,
                    applied=actual_applied,
                    relative_residual=relative,
                    absolute_residual_kn=absolute,
                    moment_field_relative_error=field_error,
                )
                history.append(
                    {
                        "step": step,
                        "axial_load_factor": factor,
                        "axial_force_kn": step_axial,
                        "pile_self_weight_factor": step_case.vertical_loads.self_weight_factor,
                        "eccentric_head_moment_kn_m": direction
                        * step_axial
                        * case.vertical_loads.eccentricity_m,
                        "second_order_iterations": outer,
                        "relative_equilibrium_error": relative,
                        "moment_field_relative_error": field_error,
                        "max_abs_displacement_m": float(
                            np.max(np.abs(solution.displacement[::2]))
                        ),
                        "max_abs_second_order_moment_kn_m": float(
                            np.max(np.abs(updated_field))
                        ),
                    }
                )
                break
            # Relaxation suppresses alternating field updates. Non-convergence
            # is an error, never a permission to return the last iterate.
            previous = 0.5 * (previous + solution.displacement)
        else:
            raise NonConvergenceError(
                f"{direction:+d} N*y field did not converge at axial step "
                f"{step}/{case.vertical_loads.load_increments} (N={step_axial:g} kN); "
                "no converged two-direction result is available"
            )
    return replace(
        solution,
        iterations=iterations,
        active_set_changes=active_changes,
        second_order_direction=direction,
        second_order_iterations=outer_iterations,
        load_step_history=tuple(history),
    )


def _recover_section_faces(
    mesh: PileMesh, displacement: FloatArray, flexural_rigidity_kn_m2: float | FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Recover actions immediately above and below every pile node."""

    count = mesh.node_count
    moment_above = np.full(count, np.nan, dtype=float)
    moment_below = np.full(count, np.nan, dtype=float)
    shear_above = np.full(count, np.nan, dtype=float)
    shear_below = np.full(count, np.nan, dtype=float)
    raw_ei = np.asarray(flexural_rigidity_kn_m2, dtype=float)
    element_ei = (
        np.full(len(mesh.element_lengths_m), float(raw_ei), dtype=float)
        if raw_ei.ndim == 0 else raw_ei
    )
    if element_ei.shape != (len(mesh.element_lengths_m),):
        raise ValueError("flexural_rigidity must be scalar or one value per element")
    for element, length in enumerate(mesh.element_lengths_m):
        end_forces = element_end_forces(
            displacement[2 * element : 2 * element + 4],
            float(length),
            float(element_ei[element]),
        )
        # finite_element.py defines k*d = [Vtop, -Mtop, -Vbottom, Mbottom].
        moment_below[element] = -end_forces[1]
        shear_below[element] = end_forces[0]
        moment_above[element + 1] = end_forces[3]
        shear_above[element + 1] = -end_forces[2]
    return moment_above, moment_below, shear_above, shear_below


def _moment_imbalance(moment_above: FloatArray, moment_below: FloatArray) -> float:
    values = np.concatenate(
        (moment_above[np.isfinite(moment_above)], moment_below[np.isfinite(moment_below)])
    )
    if values.size == 0:
        return 0.0
    positive = max(0.0, float(np.max(values)))
    negative_magnitude = max(0.0, -float(np.min(values)))
    return (positive - negative_magnitude) / max(positive, negative_magnitude, 1.0e-12)


def _choose_head_restraint(
    case: AnalysisInput,
    mesh: PileMesh,
    soil_springs: SoilSpringSystem,
    direction: int = 0,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> tuple[_NonlinearSolution, HeadRestraintResult, int]:
    """Find the bounded head stiffness that best balances moment extrema."""

    if not case.general.head_restraint:
        solution = _solve_nonlinear(case, mesh, soil_springs, 0.0, direction, flexural_rigidity_kn_m2)
        faces = _recover_section_faces(
            mesh, solution.displacement, _element_flexural_rigidity(case, mesh, flexural_rigidity_kn_m2)
        )
        imbalance = _moment_imbalance(faces[0], faces[1])
        return (
            solution,
            HeadRestraintResult(
                enabled=False,
                rotational_stiffness_kn_m_per_rad=0.0,
                imbalance_ratio=imbalance,
                evaluations=1,
                status="disabled",
            ),
            solution.iterations,
        )

    maximum_stiffness = case.general.max_head_restraint_rotational_stiffness_kn_m_per_rad
    evaluation_limit = case.general.max_head_restraint_iterations
    cache: dict[float, tuple[_NonlinearSolution, float]] = {}

    def evaluate(stiffness: float) -> tuple[_NonlinearSolution, float]:
        key = float(np.clip(stiffness, 0.0, maximum_stiffness))
        if key not in cache:
            if len(cache) >= evaluation_limit:
                raise RuntimeError("head-restraint evaluation budget exhausted")
            solution = _solve_nonlinear(case, mesh, soil_springs, key, direction, flexural_rigidity_kn_m2)
            faces = _recover_section_faces(
                mesh, solution.displacement, _element_flexural_rigidity(case, mesh, flexural_rigidity_kn_m2)
            )
            cache[key] = (solution, _moment_imbalance(faces[0], faces[1]))
        return cache[key]

    balance_tolerance = max(1.0e-3, math.sqrt(case.general.convergence_tolerance))
    unrestrained_solution, unrestrained_imbalance = evaluate(0.0)
    if abs(unrestrained_imbalance) <= balance_tolerance:
        return (
            unrestrained_solution,
            HeadRestraintResult(
                enabled=True,
                rotational_stiffness_kn_m_per_rad=0.0,
                imbalance_ratio=unrestrained_imbalance,
                evaluations=1,
                status="balanced",
            ),
            unrestrained_solution.iterations,
        )

    coarse_count = min(evaluation_limit, 11)
    if coarse_count == 1:
        coarse_stiffnesses = np.array([0.0])
    else:
        # Squared spacing resolves the often-steep low-stiffness response while
        # retaining the exact input upper bound.
        fractions = np.linspace(0.0, 1.0, coarse_count)
        coarse_stiffnesses = maximum_stiffness * fractions**2
    for stiffness in coarse_stiffnesses:
        evaluate(float(stiffness))

    ordered = sorted(cache)
    bracket: tuple[float, float] | None = None
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        left_value = cache[left][1]
        right_value = cache[right][1]
        if left_value == 0.0:
            bracket = (left, left)
            break
        if left_value * right_value <= 0.0:
            bracket = (left, right)
            break

    if bracket is not None and bracket[0] != bracket[1]:
        left, right = bracket
        left_value = cache[left][1]
        while len(cache) < evaluation_limit:
            midpoint = 0.5 * (left + right)
            _, middle_value = evaluate(midpoint)
            if abs(middle_value) <= balance_tolerance:
                break
            if left_value * middle_value <= 0.0:
                right = midpoint
            else:
                left = midpoint
                left_value = middle_value
            if right - left <= max(1.0e-6, maximum_stiffness * 1.0e-10):
                break
    elif bracket is None and len(cache) < evaluation_limit and len(ordered) >= 2:
        # If no sign change exists, minimise the absolute imbalance locally
        # around the best coarse point.  The hard guard in ``evaluate`` keeps
        # the user-specified evaluation budget authoritative.
        best_index = min(range(len(ordered)), key=lambda index: abs(cache[ordered[index]][1]))
        lower = ordered[max(0, best_index - 1)]
        upper = ordered[min(len(ordered) - 1, best_index + 1)]
        if upper > lower:
            with suppress(RuntimeError):
                minimize_scalar(
                    lambda stiffness: abs(evaluate(float(stiffness))[1]),
                    bounds=(lower, upper),
                    method="bounded",
                    options={
                        "maxiter": max(1, evaluation_limit - len(cache)),
                        "xatol": max(1.0e-6, maximum_stiffness * 1.0e-10),
                    },
                )

    selected_stiffness = min(cache, key=lambda value: abs(cache[value][1]))
    selected_solution, selected_imbalance = cache[selected_stiffness]
    balanced = abs(selected_imbalance) <= balance_tolerance
    status = "balanced" if balanced else "best achievable within stiffness bound"
    total_iterations = sum(solution.iterations for solution, _ in cache.values())
    return (
        selected_solution,
        HeadRestraintResult(
            enabled=True,
            rotational_stiffness_kn_m_per_rad=selected_stiffness,
            imbalance_ratio=selected_imbalance,
            evaluations=len(cache),
            status=status,
        ),
        total_iterations,
    )


def _weighted_component_value(components: tuple, attribute: str) -> float:
    total_length = sum(item.tributary_length_m for item in components)
    if total_length <= 0.0:
        return float("nan")
    return float(
        sum(getattr(item, attribute) * item.tributary_length_m for item in components)
        / total_length
    )


def _build_node_results(
    case: AnalysisInput,
    mesh: PileMesh,
    soil_springs: SoilSpringSystem,
    solution: _NonlinearSolution,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> tuple[NodeResults, tuple[SoilComponentResult, ...]]:
    count = mesh.node_count
    component_nodes, _, _ = _component_arrays(soil_springs)
    nodal_resistance = np.zeros(count, dtype=float)
    np.add.at(nodal_resistance, component_nodes, solution.component_resistance_kn)
    physical_soil_force = -nodal_resistance
    tributary_length = soil_springs.tributary_length_m
    soil_pressure = np.divide(
        physical_soil_force,
        case.pile.diameter_m * tributary_length,
        out=np.full(count, np.nan, dtype=float),
        where=tributary_length > 0.0,
    )

    stratum_names: list[str] = []
    representative_kq = np.full(count, np.nan, dtype=float)
    representative_kc = np.full(count, np.nan, dtype=float)
    representative_stress = np.full(count, np.nan, dtype=float)
    yielded_fraction = np.zeros(count, dtype=float)
    spring_states: list[str] = []
    component_rows: list[SoilComponentResult] = []
    component_offset = 0

    for node, nodal_spring in enumerate(soil_springs):
        components = nodal_spring.components
        component_count = len(components)
        states = solution.component_states[
            component_offset : component_offset + component_count
        ]
        resistances = solution.component_resistance_kn[
            component_offset : component_offset + component_count
        ]
        if components:
            names = tuple(dict.fromkeys(item.layer_name for item in components))
            stratum_names.append(" / ".join(names))
            representative_kq[node] = _weighted_component_value(components, "average_kq")
            representative_kc[node] = _weighted_component_value(components, "average_kc")
            representative_stress[node] = _weighted_component_value(
                components, "average_effective_stress_kpa"
            )
            limits = np.asarray([item.plastic_limit_kn for item in components], dtype=float)
            plastic_mask = states != 0
            if float(np.sum(limits)) > 0.0:
                yielded_fraction[node] = float(np.sum(limits[plastic_mask]) / np.sum(limits))
            else:
                yielded_fraction[node] = float(np.mean(plastic_mask))
            if not np.any(plastic_mask):
                spring_states.append("elastic")
            elif np.all(plastic_mask):
                sign = "+" if np.all(states > 0) else "-" if np.all(states < 0) else "mixed"
                spring_states.append(f"plastic ({sign})")
            else:
                spring_states.append("partially yielded")
        else:
            stratum_names.append("Above ground")
            spring_states.append("none")

        for component, state, resistance in zip(components, states, resistances, strict=True):
            label = "elastic" if state == 0 else "plastic (+)" if state > 0 else "plastic (-)"
            component_rows.append(
                SoilComponentResult(
                    node_number=node + 1,
                    level_m=float(mesh.levels_m[node]),
                    layer_name=component.layer_name,
                    tributary_length_m=component.tributary_length_m,
                    stiffness_kn_per_m=component.stiffness_kn_per_m,
                    plastic_limit_kn=component.plastic_limit_kn,
                    resistance_kn=float(resistance),
                    soil_force_kn=-float(resistance),
                    state=label,
                )
            )
        component_offset += component_count

    moment_above, moment_below, shear_above, shear_below = _recover_section_faces(
        mesh, solution.displacement, _element_flexural_rigidity(case, mesh, flexural_rigidity_kn_m2)
    )
    boundary_moment = np.full(count, np.nan, dtype=float)
    boundary_shear = np.full(count, np.nan, dtype=float)

    # Endpoint Winkler springs represent half of the adjacent tributary cell.
    # Their lumped nodal reactions therefore sit outside the first/last beam
    # element's recovered face action.  Move only those half-cell resultants
    # back to the interior side when reporting the mathematical pile-end
    # boundary.  The unadjusted FE faces remain in the above/below columns for
    # a complete equilibrium audit; no value is clipped or invented.
    boundary_moment[0] = moment_below[0]
    boundary_moment[-1] = moment_above[-1]
    boundary_shear[0] = shear_below[0] - physical_soil_force[0]
    boundary_shear[-1] = shear_above[-1] + physical_soil_force[-1]

    # At a force-controlled free end, nodal equilibrium gives the exact
    # exterior boundary action without subtracting nearly equal beam terms.
    # Retain member-force recovery for prescribed end movements, whose support
    # reaction is itself an analysis result rather than a known input action.
    last_lateral_dof = 2 * (count - 1)
    last_rotational_dof = last_lateral_dof + 1
    if 0 not in solution.prescribed:
        boundary_shear[0] = (
            solution.applied[0] - solution.restraint_diagonal[0] * solution.displacement[0]
        )
    if 1 not in solution.prescribed:
        boundary_moment[0] = (
            -solution.applied[1] + solution.restraint_diagonal[1] * solution.displacement[1]
        )
    if last_lateral_dof not in solution.prescribed:
        boundary_shear[-1] = (
            -solution.applied[last_lateral_dof]
            + solution.restraint_diagonal[last_lateral_dof]
            * solution.displacement[last_lateral_dof]
        )
    if last_rotational_dof not in solution.prescribed:
        boundary_moment[-1] = (
            solution.applied[last_rotational_dof]
            - solution.restraint_diagonal[last_rotational_dof]
            * solution.displacement[last_rotational_dof]
        )
    axial_result = solve_axial(case, mesh)
    nodes = NodeResults(
        node_number=np.arange(1, count + 1, dtype=np.int64),
        level_m=np.asarray(mesh.levels_m, dtype=float),
        depth_below_head_m=np.asarray(mesh.depths_m, dtype=float),
        depth_below_ground_m=case.soil.top_level_m - np.asarray(mesh.levels_m, dtype=float),
        stratum=tuple(stratum_names),
        effective_stress_kpa=representative_stress,
        kq=representative_kq,
        kc=representative_kc,
        spring_stiffness_kn_per_m=np.asarray(soil_springs.stiffness_kn_per_m),
        plastic_limit_kn=np.asarray(soil_springs.plastic_limit_kn),
        soil_force_kn=physical_soil_force,
        soil_pressure_kpa=soil_pressure,
        displacement_m=solution.displacement[0::2].copy(),
        rotation_rad=solution.displacement[1::2].copy(),
        moment_above_kn_m=moment_above,
        moment_below_kn_m=moment_below,
        shear_above_kn=shear_above,
        shear_below_kn=shear_below,
        boundary_moment_kn_m=boundary_moment,
        boundary_shear_kn=boundary_shear,
        yielded_fraction=yielded_fraction,
        spring_state=tuple(spring_states),
        axial_force_kn=axial_result.axial_force_kn,
        axial_displacement_m=axial_result.displacement_m,
        frictional_pressure_kpa=axial_result.shaft_stress_kpa,
        frictional_force_kn=axial_result.shaft_force_kn,
        end_bearing_force_kn=np.r_[np.zeros(count - 1), axial_result.toe_force_kn],
        end_bearing_pressure_kpa=np.r_[np.zeros(count - 1), axial_result.toe_pressure_kpa],
        second_order_moment_kn_m=(
            solution.second_order_direction
            * axial_result.axial_force_kn
            * solution.displacement[::2]
        ),
    )
    return nodes, tuple(component_rows)


def _restraint_checks(
    case: AnalysisInput, mesh: PileMesh, displacement: FloatArray
) -> tuple[RestraintCheck, ...]:
    checks: list[RestraintCheck] = []
    for index, restraint in enumerate(case.restraints):
        node = mesh.index_at_level(restraint.level_m)
        lateral_displacement = float(displacement[2 * node])
        rotation = float(displacement[2 * node + 1])

        def utilisation(value: float, limit: float | None) -> float | None:
            if limit is None:
                return None
            if limit == 0.0:
                return 0.0 if value == 0.0 else float("inf")
            return abs(value) / limit

        displacement_use = utilisation(
            lateral_displacement, restraint.max_lateral_displacement_m
        )
        rotation_use = utilisation(rotation, restraint.max_rotation_rad)
        passed = all(
            value is None or value <= 1.0 + case.general.convergence_tolerance
            for value in (displacement_use, rotation_use)
        )
        checks.append(
            RestraintCheck(
                name=restraint.name or f"Restraint {index + 1}",
                node_number=node + 1,
                level_m=restraint.level_m,
                displacement_m=lateral_displacement,
                rotation_rad=rotation,
                lateral_force_kn=-restraint.lateral_stiffness_kn_per_m * lateral_displacement,
                rotational_moment_kn_m=-restraint.rotational_stiffness_kn_m_per_rad * rotation,
                displacement_utilisation=displacement_use,
                rotation_utilisation=rotation_use,
                passed=passed,
            )
        )
    return tuple(checks)


def _global_equilibrium(
    mesh: PileMesh,
    solution: _NonlinearSolution,
    soil_springs: SoilSpringSystem,
) -> tuple[float, float]:
    component_nodes, _, _ = _component_arrays(soil_springs)
    internal_soil = np.zeros_like(solution.applied)
    np.add.at(
        internal_soil,
        2 * component_nodes,
        solution.component_resistance_kn,
    )
    internal = (
        solution.beam_stiffness @ solution.displacement
        + solution.restraint_diagonal * solution.displacement
        + internal_soil
    )
    prescribed_reaction = np.zeros_like(solution.applied)
    for dof in solution.prescribed:
        prescribed_reaction[dof] = internal[dof] - solution.applied[dof]

    # Convert positive internal spring terms into physical forces acting on the
    # pile, then add exact reactions at prescribed DOFs.
    external = (
        solution.applied
        - internal_soil
        - solution.restraint_diagonal * solution.displacement
        + prescribed_reaction
    )
    force_imbalance = float(np.sum(external[0::2]))
    moment_imbalance = float(np.sum(external[1::2] + external[0::2] * mesh.depths_m))
    return force_imbalance, moment_imbalance


def _allowable_warnings(case: AnalysisInput, nodes: NodeResults) -> list[str]:
    allowable = case.allowable_maxima
    checks = (
        ("soil pressure", allowable.max_soil_pressure_kpa, nodes.soil_pressure_kpa),
        ("soil force", allowable.max_soil_force_kn, nodes.soil_force_kn),
        (
            "lateral displacement",
            allowable.max_lateral_displacement_m,
            nodes.displacement_m,
        ),
        ("rotation", allowable.max_rotation_rad, nodes.rotation_rad),
        (
            "shear force",
            allowable.max_shear_force_kn,
            np.concatenate(
                (
                    nodes.shear_above_kn,
                    nodes.shear_below_kn,
                    nodes.boundary_shear_kn,
                )
            ),
        ),
        (
            "bending moment",
            allowable.max_bending_moment_kn_m,
            np.concatenate(
                (
                    nodes.moment_above_kn_m,
                    nodes.moment_below_kn_m,
                    nodes.boundary_moment_kn_m,
                )
            ),
        ),
    )
    warnings: list[str] = []
    for label, limit, values in checks:
        finite = np.asarray(values)[np.isfinite(values)]
        if limit is not None and finite.size and float(np.max(np.abs(finite))) > limit:
            warnings.append(f"{label} exceeds its reporting limit of {limit:g}")
    return warnings


def _analysis_warnings(
    case: AnalysisInput,
    nodes: NodeResults,
    restraint_checks: tuple[RestraintCheck, ...],
    head_restraint: HeadRestraintResult,
    solution: _NonlinearSolution,
) -> tuple[str, ...]:
    warnings = _allowable_warnings(case, nodes)
    if solution.condition_number > 1.0e12:
        warnings.append(
            f"scaled tangent condition number is high ({solution.condition_number:.3e})"
        )
    if any(not check.passed for check in restraint_checks):
        warnings.append("one or more restraint movement limits are exceeded")
    if head_restraint.enabled and head_restraint.status != "balanced":
        warnings.append(
            "moment extrema could not be fully balanced within the head-stiffness bound"
        )
    if any(
        layer.friction_angle_deg > 0.0
        and (
            layer.undrained_shear_strength_at_top_kpa > 0.0
            or layer.undrained_shear_strength_gradient_kpa_per_m != 0.0
        )
        for layer in case.soil.layers
    ):
        warnings.append(
            "a stratum combines the cu-labelled strength input with non-zero friction; "
            "the value is treated as Brinch Hansen cohesion c"
        )
    if np.any(nodes.effective_stress_kpa[np.isfinite(nodes.effective_stress_kpa)] < 0.0):
        warnings.append("negative effective vertical stress occurs in the soil profile")
    return tuple(dict.fromkeys(warnings))


def _analyze_core(
    case: AnalysisInput, direction: int = 0,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> _CoreResult:
    mesh = build_mesh(case)
    soil_springs = build_soil_springs(case, mesh)
    solution, head_result, total_iterations = _choose_head_restraint(
        case, mesh, soil_springs, direction, flexural_rigidity_kn_m2
    )
    nodes, component_rows = _build_node_results(
        case, mesh, soil_springs, solution, flexural_rigidity_kn_m2
    )
    restraint_checks = _restraint_checks(case, mesh, solution.displacement)
    force_imbalance, moment_imbalance = _global_equilibrium(mesh, solution, soil_springs)
    warnings = _analysis_warnings(case, nodes, restraint_checks, head_result, solution)
    if solution.prescribed:
        boundary_statement = (
            "Free boundary conditions converged directly to finite-element equilibrium; "
            "prescribed displacements and rotations were imposed exactly by matrix "
            "partitioning. Exact pile-end actions were recovered from endpoint "
            "equilibrium by placing endpoint Winkler half-cell reactions on the "
            "interior side; unadjusted FE faces are retained separately. No clipping "
            "or extrapolation was used."
        )
    else:
        boundary_statement = (
            "All load and restraint boundary conditions converged directly to "
            "finite-element equilibrium. Exact pile-end actions were recovered from "
            "endpoint equilibrium by placing endpoint Winkler half-cell reactions on "
            "the interior side; unadjusted FE faces are retained separately. No "
            "clipping or extrapolation was used."
        )
    if direction:
        boundary_statement += (
            " The signed N*y field is included through consistent element loads; "
            "reported bending moments already include it. Displacements are relative "
            "to the original pile axis. The condition number describes the frozen-field "
            "lateral tangent; it is not an axial buckling check."
        )
    diagnostics = AnalysisDiagnostics(
        converged=True,
        nonlinear_iterations=solution.iterations,
        total_nonlinear_iterations=total_iterations,
        active_set_changes=solution.active_set_changes,
        relative_equilibrium_error=solution.relative_residual,
        absolute_equivalent_force_residual_kn=solution.absolute_residual_kn,
        constitutive_error_kn=solution.constitutive_error_kn,
        prescribed_dof_error=solution.prescribed_error,
        scaled_condition_number=solution.condition_number,
        global_force_imbalance_kn=force_imbalance,
        global_moment_imbalance_kn_m=moment_imbalance,
        mesh_error_estimate=None,
        boundary_condition_statement=boundary_statement,
        warnings=warnings,
        second_order_iterations=solution.second_order_iterations,
        axial_load_steps=len(solution.load_step_history),
        moment_field_relative_error=solution.moment_field_relative_error,
    )
    element_ei = _element_flexural_rigidity(case, mesh, flexural_rigidity_kn_m2)
    result = AnalysisResult(
        case=case,
        nodes=nodes,
        soil_components=component_rows,
        restraint_checks=restraint_checks,
        head_restraint=head_result,
        diagnostics=diagnostics,
        displacement_vector=solution.displacement,
        flexural_rigidity_kn_m2=float(np.mean(element_ei)),
        element_flexural_rigidity_kn_m2=np.asarray(element_ei, dtype=float),
        case_label={0: "Lateral loads only", 1: "+N y field", -1: "-N y field"}[direction],
        second_order_direction=direction,
        load_step_history=solution.load_step_history,
    )
    return _CoreResult(result=result, mesh=mesh, solution=solution)


def _relative_mesh_error(coarse: NodeResults, refined: NodeResults) -> float:
    """Compare physically comparable fields after interpolation to coarse nodes."""

    coarse_depth = coarse.depth_below_head_m
    refined_depth = refined.depth_below_head_m
    fields = (
        (coarse.displacement_m, refined.displacement_m, 1.0e-6),
        (coarse.rotation_rad, refined.rotation_rad, 1.0e-6),
        (coarse.moment_kn_m, refined.moment_kn_m, 1.0),
        (coarse.shear_kn, refined.shear_kn, 1.0),
        (coarse.soil_pressure_kpa, refined.soil_pressure_kpa, 1.0),
    )
    errors: list[float] = []
    for coarse_values, refined_values, floor in fields:
        finite_refined = np.isfinite(refined_values)
        if np.count_nonzero(finite_refined) < 2:
            continue
        interpolated = np.interp(
            coarse_depth,
            refined_depth[finite_refined],
            refined_values[finite_refined],
        )
        valid = np.isfinite(coarse_values) & np.isfinite(interpolated)
        if not np.any(valid):
            continue
        denominator = max(
            floor,
            float(np.max(np.abs(coarse_values[valid]))),
            float(np.max(np.abs(interpolated[valid]))),
        )
        difference = float(np.max(np.abs(coarse_values[valid] - interpolated[valid])))
        errors.append(difference / denominator)
    return max(errors, default=0.0)


def _analyze_direction(
    case: AnalysisInput, *, estimate_mesh_error: bool = False, direction: int = 0,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> AnalysisResult:
    """Run a complete analysis and optionally perform a half-spacing error check."""

    if not isinstance(case, AnalysisInput):
        raise TypeError("case must be an AnalysisInput")
    if not isinstance(estimate_mesh_error, bool):
        raise TypeError("estimate_mesh_error must be a boolean")
    coarse = _analyze_core(case, direction, flexural_rigidity_kn_m2)
    if not estimate_mesh_error or flexural_rigidity_kn_m2 is not None:
        return coarse.result

    refined_general = replace(
        case.general,
        max_node_spacing_m=0.5 * case.general.max_node_spacing_m,
    )
    try:
        refined_case = replace(case, general=refined_general)
        refined = _analyze_core(refined_case, direction)
    except ValueError as exc:
        warning = f"mesh-error estimate skipped: {exc}"
        diagnostics = replace(
            coarse.result.diagnostics,
            warnings=coarse.result.diagnostics.warnings + (warning,),
        )
        return replace(coarse.result, diagnostics=diagnostics)

    mesh_error = _relative_mesh_error(coarse.result.nodes, refined.result.nodes)
    warnings = coarse.result.diagnostics.warnings
    if mesh_error > 0.05:
        warnings += (
            f"mesh refinement changes at least one response by {mesh_error:.1%}; "
            "reduce maximum node spacing",
        )
    diagnostics = replace(
        coarse.result.diagnostics,
        mesh_error_estimate=mesh_error,
        warnings=warnings,
    )
    return replace(coarse.result, diagnostics=diagnostics)


def _maximum_absolute_moment(result: AnalysisResult) -> float:
    return max(
        abs(item.value) for item in result.extrema if item.variable == "Bending moment"
    )


def _single_axial_load_result(
    case: AnalysisInput, *, estimate_mesh_error: bool = False,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> AnalysisResult:
    """Analyse one signed axial head load, including both eccentric/N-y directions."""

    axial = case.vertical_loads.axial_force_kn
    if axial == 0.0 and not case.vertical_loads.include_pile_self_weight:
        result = _analyze_direction(case, estimate_mesh_error=estimate_mesh_error, flexural_rigidity_kn_m2=flexural_rigidity_kn_m2)
        return replace(result, case_label=f"N = {axial:g} kN — lateral loads only")

    cases = []
    for direction in (1, -1):
        try:
            item = _analyze_direction(
                case, estimate_mesh_error=estimate_mesh_error, direction=direction, flexural_rigidity_kn_m2=flexural_rigidity_kn_m2
            )
        except AnalysisError as exc:
            raise type(exc)(f"{direction:+d} N*y/eccentricity case: {exc}") from exc
        label = (
            f"N = {axial:g} kN — "
            f"{'+' if direction > 0 else '-'} eccentricity / "
            f"{'+' if direction > 0 else '-'}N y field"
        )
        cases.append(replace(item, case_label=label))

    governing = max(cases, key=_maximum_absolute_moment)
    return replace(governing, directional_cases=tuple(cases))


def analyze(
    case: AnalysisInput, *, estimate_mesh_error: bool = False,
    flexural_rigidity_kn_m2: float | FloatArray | None = None,
) -> AnalysisResult:
    """Analyse the automatically factored axial action envelope.

    Compression is positive.  Pile self-weight is a distributed permanent body
    action and is transferred through the same axial t-z/q-z system as the head
    action.  Every axial endpoint is checked in both eccentricity/N-y directions.
    """
    if not isinstance(case, AnalysisInput):
        raise TypeError("case must be an AnalysisInput")
    if not isinstance(estimate_mesh_error, bool):
        raise TypeError("estimate_mesh_error must be a boolean")

    all_cases: list[AnalysisResult] = []
    for index, (axial, self_weight_factor, action_label) in enumerate(
        case.vertical_loads.design_action_cases()
    ):
        endpoint_vertical = replace(
            case.vertical_loads,
            axial_force_kn=axial,
            min_axial_compressive_load_kn=axial,
            max_axial_compressive_load_kn=axial,
            self_weight_factor=self_weight_factor,
        )
        endpoint_case = replace(case, vertical_loads=endpoint_vertical)
        endpoint_result = _single_axial_load_result(
            endpoint_case, estimate_mesh_error=estimate_mesh_error,
            flexural_rigidity_kn_m2=flexural_rigidity_kn_m2,
        )
        endpoint_cases = endpoint_result.directional_cases or (endpoint_result,)
        total_action_cases = len(case.vertical_loads.design_action_cases())
        endpoint_name = (
            "Axial" if total_action_cases == 1
            else ("Min ULS" if index == 0 else "Max ULS")
        )
        for item in endpoint_cases:
            all_cases.append(replace(
                item,
                case_label=(
                    f"{endpoint_name} axial action: NEd(head)={axial:g} kN; {action_label} — "
                    + item.case_label.split(" — ", 1)[-1]
                ),
                directional_cases=(),
            ))

    if not all_cases:
        raise AnalysisError("no axial action cases were generated")
    governing = max(all_cases, key=_maximum_absolute_moment)
    if len(all_cases) == 1:
        return all_cases[0]
    return replace(governing, case=case, directional_cases=tuple(all_cases))


# British spelling is convenient for engineering callers and is intentionally
# an alias, not a second implementation.
analyse = analyze


__all__ = [
    "AnalysisError",
    "CollapseError",
    "NonConvergenceError",
    "analyse",
    "analyze",
]
