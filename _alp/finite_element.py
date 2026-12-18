"""Euler--Bernoulli beam finite elements for the lateral-pile model.

Sign convention
---------------
Elements are ordered from their shallower (top) node to their deeper
(bottom) node.  The local coordinate ``z`` therefore increases with depth.
Lateral displacement ``y`` and lateral force are positive in the same chosen
horizontal direction, and the rotational degree of freedom is
``theta = dy/dz``.  The recovered section actions are

``M = EI * d2y/dz2`` and ``V = dM/dz = EI * d3y/dz3``.

Thus the degrees of freedom and their work-conjugate nodal loads are ordered
``[y_top, theta_top, y_bottom, theta_bottom]`` and
``[F_top, C_top, F_bottom, C_bottom]``.  For an element without a member load,
the resisting end-force vector ``k @ d`` is related to the physical section
actions by ``[V(0), -M(0), -V(L), M(L)]``.  This explicit convention avoids
the common sign ambiguity caused by treating depth as the beam axis.

All structural quantities may use any consistent unit system.  The rest of
the package uses kN and metres, so flexural rigidity is normally in kN m2.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve as solve_symmetric_system

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

__all__ = [
    "ElementResponse",
    "PartitionedSolution",
    "assemble_global_stiffness",
    "beam_element_stiffness",
    "element_end_forces",
    "euler_bernoulli_stiffness",
    "hermite_shape_functions",
    "moment_field_loads",
    "recover_displacement_rotation",
    "recover_element_response",
    "recover_moment_shear",
    "solve_partitioned",
]


@dataclass(frozen=True)
class PartitionedSolution:
    """Result of a stiffness solve with exactly imposed displacements.

    ``reactions`` is the full residual ``K @ displacements - loads``.  Its
    entries at prescribed DOFs are support reactions; entries at free DOFs
    are the floating-point equilibrium residual and should be near zero.
    """

    displacements: FloatArray
    reactions: FloatArray
    free_dofs: IntArray
    prescribed_dofs: IntArray


@dataclass(frozen=True)
class ElementResponse:
    """Displacement and section-action fields recovered within one element."""

    local_depth: FloatArray
    displacement: FloatArray
    rotation: FloatArray
    moment: FloatArray
    shear: FloatArray


def _positive_finite_scalar(value: float, name: str) -> float:
    """Return ``value`` as a float after validating a physical magnitude."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite value greater than zero")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite value greater than zero") from error
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite value greater than zero")
    return result


def _element_displacement_vector(values: ArrayLike) -> FloatArray:
    """Validate the four nodal degrees of freedom for a beam element."""

    vector = np.asarray(values, dtype=float)
    if vector.shape != (4,):
        raise ValueError("element_displacements must contain exactly four values")
    if not np.all(np.isfinite(vector)):
        raise ValueError("element_displacements must contain only finite values")
    return vector


def euler_bernoulli_stiffness(length: float, flexural_rigidity: float) -> FloatArray:
    """Return the 4-by-4 stiffness matrix of a prismatic beam element.

    Parameters
    ----------
    length:
        Element length measured in the positive-depth direction.
    flexural_rigidity:
        Constant ``EI`` over the element.
    """

    element_length = _positive_finite_scalar(length, "length")
    ei = _positive_finite_scalar(flexural_rigidity, "flexural_rigidity")
    length_squared = element_length * element_length
    scale = ei / (element_length**3)

    return scale * np.array(
        [
            [12.0, 6.0 * element_length, -12.0, 6.0 * element_length],
            [
                6.0 * element_length,
                4.0 * length_squared,
                -6.0 * element_length,
                2.0 * length_squared,
            ],
            [-12.0, -6.0 * element_length, 12.0, -6.0 * element_length],
            [
                6.0 * element_length,
                2.0 * length_squared,
                -6.0 * element_length,
                4.0 * length_squared,
            ],
        ],
        dtype=float,
    )


# A descriptive alias for callers that do not need the formulation in the
# function name.
beam_element_stiffness = euler_bernoulli_stiffness


def moment_field_loads(node_depths: ArrayLike, moment_kn_m: ArrayLike) -> FloatArray:
    """Consistent loads integral(B_curvature.T * M dz) for a linear nodal field.

    Each element contributes [dM/dz, -Mtop, -dM/dz, Mbottom]. Internal
    rotational terms cancel for a continuous field. This is not a set of
    independently applied point couples, and has zero net rigid-body work.
    """
    depths = np.asarray(node_depths, dtype=float)
    moments = np.asarray(moment_kn_m, dtype=float)
    if depths.ndim != 1 or depths.size < 2 or moments.shape != depths.shape:
        raise ValueError("depths and moment field must contain matching arrays of 2+ nodes")
    if not np.all(np.isfinite(depths)) or not np.all(np.isfinite(moments)):
        raise ValueError("depths and moment field must be finite")
    lengths = np.diff(depths)
    if np.any(lengths <= 0.0):
        raise ValueError("depths must increase strictly")
    slopes = np.diff(moments) / lengths
    loads = np.zeros(2 * depths.size)
    loads[:-2:2] += slopes
    loads[2::2] -= slopes
    loads[1:-2:2] -= moments[:-1]
    loads[3::2] += moments[1:]
    return loads


def assemble_global_stiffness(
    node_depths: ArrayLike, flexural_rigidity: float | ArrayLike
) -> FloatArray:
    """Assemble the beam stiffness matrix for a top-to-bottom line mesh.

    Each node has two interleaved DOFs: ``[y_0, theta_0, y_1, theta_1, ...]``.
    ``flexural_rigidity`` may be one positive scalar for all elements or one
    value per interval in ``node_depths``.  The routine assembles only the beam
    contribution; Winkler springs and discrete restraints can be added to the
    appropriate diagonal entries by the nonlinear solver.
    """

    depths = np.asarray(node_depths, dtype=float)
    if depths.ndim != 1 or depths.size < 2:
        raise ValueError("node_depths must be a one-dimensional array of 2+ nodes")
    if not np.all(np.isfinite(depths)):
        raise ValueError("node_depths must contain only finite values")

    lengths = np.diff(depths)
    if np.any(lengths <= 0.0):
        raise ValueError("node_depths must be strictly increasing with depth")

    raw_ei = np.asarray(flexural_rigidity, dtype=float)
    if raw_ei.ndim == 0:
        element_ei = np.full(lengths.size, float(raw_ei), dtype=float)
    elif raw_ei.shape == lengths.shape:
        element_ei = raw_ei
    else:
        raise ValueError("flexural_rigidity must be a scalar or have one value per element")
    if not np.all(np.isfinite(element_ei)) or np.any(element_ei <= 0.0):
        raise ValueError("all flexural_rigidity values must be finite and positive")

    stiffness = np.zeros((2 * depths.size, 2 * depths.size), dtype=float)
    for element_index, (length, ei) in enumerate(zip(lengths, element_ei, strict=False)):
        element_dofs = np.arange(2 * element_index, 2 * element_index + 4)
        stiffness[np.ix_(element_dofs, element_dofs)] += euler_bernoulli_stiffness(length, ei)
    return stiffness


def _normalise_prescribed_dofs(
    system_size: int,
    prescribed_dofs: Mapping[int, float] | ArrayLike | None,
    prescribed_values: ArrayLike | None,
) -> tuple[IntArray, FloatArray]:
    """Convert either supported prescribed-DOF input form to sorted arrays."""

    if isinstance(prescribed_dofs, Mapping):
        if prescribed_values is not None:
            raise ValueError(
                "prescribed_values must be omitted when prescribed_dofs is a mapping"
            )
        items = sorted(prescribed_dofs.items())
        raw_dofs = np.asarray([item[0] for item in items])
        try:
            numeric_dofs = raw_dofs.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("prescribed_dofs must contain integers") from error
        if not np.all(np.isfinite(numeric_dofs)) or not np.all(
            numeric_dofs == np.floor(numeric_dofs)
        ):
            raise ValueError("prescribed_dofs must contain integers")
        dofs = numeric_dofs.astype(np.intp)
        values = np.asarray([item[1] for item in items], dtype=float)
    else:
        if prescribed_dofs is None:
            if prescribed_values is not None:
                raise ValueError("prescribed_values were supplied without DOFs")
            dofs = np.empty(0, dtype=np.intp)
            values = np.empty(0, dtype=float)
        else:
            raw_dofs = np.asarray(prescribed_dofs)
            if raw_dofs.ndim != 1:
                raise ValueError("prescribed_dofs must be one-dimensional")
            # Avoid silently truncating inputs such as 1.5 to integer DOF 1.
            try:
                numeric_dofs = raw_dofs.astype(float)
            except (TypeError, ValueError) as error:
                raise ValueError("prescribed_dofs must contain integers") from error
            if not np.all(np.isfinite(numeric_dofs)) or not np.all(
                numeric_dofs == np.floor(numeric_dofs)
            ):
                raise ValueError("prescribed_dofs must contain integers")
            dofs = numeric_dofs.astype(np.intp)
            if prescribed_values is None:
                if dofs.size:
                    raise ValueError(
                        "prescribed_values are required when DOFs are not a mapping"
                    )
                values = np.empty(0, dtype=float)
            else:
                values = np.asarray(prescribed_values, dtype=float)
                if values.shape != dofs.shape:
                    raise ValueError(
                        "prescribed_values must have the same shape as prescribed_dofs"
                    )

    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("prescribed displacement values must be a finite 1-D array")
    if dofs.size and (np.any(dofs < 0) or np.any(dofs >= system_size)):
        raise ValueError("a prescribed DOF lies outside the stiffness matrix")
    if np.unique(dofs).size != dofs.size:
        raise ValueError("prescribed DOFs must not contain duplicates")

    if dofs.size:
        order = np.argsort(dofs)
        dofs = dofs[order]
        values = values[order]
    return dofs, values


def solve_partitioned(
    stiffness: ArrayLike,
    loads: ArrayLike,
    prescribed_dofs: Mapping[int, float] | ArrayLike | None = None,
    prescribed_values: ArrayLike | None = None,
) -> PartitionedSolution:
    """Solve ``K u = f`` while imposing prescribed DOFs by partitioning.

    Prescribed values are imposed exactly; no large penalty stiffness is used.
    They can be supplied either as a ``{dof: value}`` mapping or as parallel
    ``prescribed_dofs`` and ``prescribed_values`` arrays.  Non-zero prescribed
    values are included through ``f_f - K_fc u_c`` before solving the free
    partition.
    """

    matrix = np.asarray(stiffness, dtype=float)
    force = np.asarray(loads, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("stiffness must be a square matrix")
    if force.shape != (matrix.shape[0],):
        raise ValueError("loads must be a vector matching the stiffness matrix")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(force)):
        raise ValueError("stiffness and loads must contain only finite values")

    fixed, fixed_values = _normalise_prescribed_dofs(
        matrix.shape[0], prescribed_dofs, prescribed_values
    )
    free_mask = np.ones(matrix.shape[0], dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)

    displacement = np.zeros(matrix.shape[0], dtype=float)
    displacement[fixed] = fixed_values
    if free.size:
        right_hand_side = force[free]
        if fixed.size:
            right_hand_side = right_hand_side - matrix[np.ix_(free, fixed)] @ fixed_values
        free_stiffness = matrix[np.ix_(free, free)]
        try:
            # The assembled FE matrix is symmetric.  LAPACK's symmetric
            # indefinite solver is materially more accurate than a generic LU
            # solve for meshes containing a very short mandatory interval (for
            # example, a pile head only millimetres above the soil surface).
            displacement[free] = solve_symmetric_system(
                free_stiffness,
                right_hand_side,
                assume_a="sym",
                check_finite=False,
            )
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError(
                "the free stiffness partition is singular; add sufficient restraints"
            ) from error

    reactions = matrix @ displacement - force
    return PartitionedSolution(
        displacements=displacement,
        reactions=reactions,
        free_dofs=free.astype(np.intp, copy=False),
        prescribed_dofs=fixed,
    )


def hermite_shape_functions(
    local_depth: ArrayLike, length: float, derivative_order: int = 0
) -> FloatArray:
    """Evaluate cubic Hermite shapes or their depth derivatives.

    ``derivative_order`` may be 0, 1, 2, or 3.  The final array dimension is
    always four and corresponds to ``[y_top, theta_top, y_bottom,
    theta_bottom]``.  A scalar depth therefore returns shape ``(4,)`` while an
    array of depths returns ``(..., 4)``.
    """

    element_length = _positive_finite_scalar(length, "length")
    if derivative_order not in (0, 1, 2, 3):
        raise ValueError("derivative_order must be 0, 1, 2, or 3")

    depth = np.asarray(local_depth, dtype=float)
    if not np.all(np.isfinite(depth)):
        raise ValueError("local_depth must contain only finite values")
    tolerance = 100.0 * np.finfo(float).eps * max(1.0, element_length)
    if np.any(depth < -tolerance) or np.any(depth > element_length + tolerance):
        raise ValueError("local_depth must lie within the element [0, length]")
    # Clip round-off at mesh interfaces so the Kronecker endpoint properties
    # remain exact when a depth was produced by subtraction of global values.
    depth = np.clip(depth, 0.0, element_length)
    xi = depth / element_length

    if derivative_order == 0:
        values = (
            1.0 - 3.0 * xi**2 + 2.0 * xi**3,
            element_length * (xi - 2.0 * xi**2 + xi**3),
            3.0 * xi**2 - 2.0 * xi**3,
            element_length * (-(xi**2) + xi**3),
        )
    elif derivative_order == 1:
        values = (
            (-6.0 * xi + 6.0 * xi**2) / element_length,
            1.0 - 4.0 * xi + 3.0 * xi**2,
            (6.0 * xi - 6.0 * xi**2) / element_length,
            -2.0 * xi + 3.0 * xi**2,
        )
    elif derivative_order == 2:
        values = (
            (-6.0 + 12.0 * xi) / (element_length**2),
            (-4.0 + 6.0 * xi) / element_length,
            (6.0 - 12.0 * xi) / (element_length**2),
            (-2.0 + 6.0 * xi) / element_length,
        )
    else:
        values = (
            np.full_like(xi, 12.0 / (element_length**3), dtype=float),
            np.full_like(xi, 6.0 / (element_length**2), dtype=float),
            np.full_like(xi, -12.0 / (element_length**3), dtype=float),
            np.full_like(xi, 6.0 / (element_length**2), dtype=float),
        )

    return np.stack(values, axis=-1).astype(float, copy=False)


def recover_displacement_rotation(
    element_displacements: ArrayLike, length: float, local_depth: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Recover the Hermite-interpolated displacement and ``dy/dz`` rotation."""

    dofs = _element_displacement_vector(element_displacements)
    displacement = hermite_shape_functions(local_depth, length, 0) @ dofs
    rotation = hermite_shape_functions(local_depth, length, 1) @ dofs
    return np.asarray(displacement, dtype=float), np.asarray(rotation, dtype=float)


def recover_moment_shear(
    element_displacements: ArrayLike,
    length: float,
    flexural_rigidity: float,
    local_depth: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Recover ``M = EI y''`` and ``V = EI y'''`` from an element solution.

    This is the direct kinematic recovery from the cubic displacement field.
    It is exact for the load-free spans used between discrete pile springs and
    loads.  If distributed member loads are introduced later, element end
    actions should also subtract their consistent nodal load vector via
    :func:`element_end_forces`.
    """

    dofs = _element_displacement_vector(element_displacements)
    ei = _positive_finite_scalar(flexural_rigidity, "flexural_rigidity")
    moment = ei * (hermite_shape_functions(local_depth, length, 2) @ dofs)
    shear = ei * (hermite_shape_functions(local_depth, length, 3) @ dofs)
    return np.asarray(moment, dtype=float), np.asarray(shear, dtype=float)


def recover_element_response(
    element_displacements: ArrayLike,
    length: float,
    flexural_rigidity: float,
    local_depth: ArrayLike | None = None,
    *,
    number_of_points: int = 21,
) -> ElementResponse:
    """Recover all beam fields at requested local depths.

    If ``local_depth`` is omitted, ``number_of_points`` equally spaced points,
    including both ends, are returned.  Passing explicit depths takes
    precedence over ``number_of_points``.
    """

    element_length = _positive_finite_scalar(length, "length")
    if local_depth is None:
        if isinstance(number_of_points, bool) or not isinstance(
            number_of_points, (int, np.integer)
        ):
            raise ValueError("number_of_points must be an integer")
        if number_of_points < 2:
            raise ValueError("number_of_points must be at least two")
        depths = np.linspace(0.0, element_length, int(number_of_points))
    else:
        depths = np.asarray(local_depth, dtype=float)

    displacement, rotation = recover_displacement_rotation(
        element_displacements, element_length, depths
    )
    moment, shear = recover_moment_shear(
        element_displacements, element_length, flexural_rigidity, depths
    )
    return ElementResponse(
        local_depth=np.asarray(depths, dtype=float),
        displacement=displacement,
        rotation=rotation,
        moment=moment,
        shear=shear,
    )


def element_end_forces(
    element_displacements: ArrayLike,
    length: float,
    flexural_rigidity: float,
    equivalent_nodal_load: ArrayLike | None = None,
) -> FloatArray:
    """Return the element's resisting generalized forces ``k d - p``.

    ``p`` is an optional *member-load* equivalent nodal vector in the same
    positive directions as the element DOFs.  Applied loads that already act
    directly at a mesh node belong in the global load vector and must not be
    subtracted here.  With no member load, physical section actions map to the
    returned vector as ``[V_top, -M_top, -V_bottom, M_bottom]``.
    """

    dofs = _element_displacement_vector(element_displacements)
    if equivalent_nodal_load is None:
        member_load = np.zeros(4, dtype=float)
    else:
        member_load = np.asarray(equivalent_nodal_load, dtype=float)
        if member_load.shape != (4,) or not np.all(np.isfinite(member_load)):
            raise ValueError("equivalent_nodal_load must contain four finite values")
    return euler_bernoulli_stiffness(length, flexural_rigidity) @ dofs - member_load
