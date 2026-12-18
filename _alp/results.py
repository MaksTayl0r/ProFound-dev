"""Typed analysis results shared by reporting, plotting, and the user interface."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .models import AnalysisInput
from .version import __version__

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _json_number(value: float) -> float | None:
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


@dataclass(frozen=True)
class Extremum:
    """One maximum or minimum, including the side of a possible nodal jump."""

    variable: str
    kind: str
    value: float
    node_number: int
    level_m: float
    face: str = "node"

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "kind": self.kind,
            "value": self.value,
            "node_number": self.node_number,
            "level_m": self.level_m,
            "face": self.face,
        }


@dataclass(frozen=True)
class NodeResults:
    """All required outputs at pile nodes, in head-to-toe order."""

    node_number: IntArray
    level_m: FloatArray
    depth_below_head_m: FloatArray
    depth_below_ground_m: FloatArray
    stratum: tuple[str, ...]
    effective_stress_kpa: FloatArray
    kq: FloatArray
    kc: FloatArray
    spring_stiffness_kn_per_m: FloatArray
    plastic_limit_kn: FloatArray
    soil_force_kn: FloatArray
    soil_pressure_kpa: FloatArray
    displacement_m: FloatArray
    rotation_rad: FloatArray
    moment_above_kn_m: FloatArray
    moment_below_kn_m: FloatArray
    shear_above_kn: FloatArray
    shear_below_kn: FloatArray
    boundary_moment_kn_m: FloatArray
    boundary_shear_kn: FloatArray
    yielded_fraction: FloatArray
    spring_state: tuple[str, ...]

    axial_force_kn: FloatArray | None = None
    frictional_pressure_kpa: FloatArray | None = None
    frictional_force_kn: FloatArray | None = None
    end_bearing_force_kn: FloatArray | None = None
    end_bearing_pressure_kpa: FloatArray | None = None
    second_order_moment_kn_m: FloatArray | None = None
    axial_displacement_m: FloatArray | None = None

    def __post_init__(self) -> None:
        count = len(self.node_number)
        for name in (
            "axial_force_kn",
            "frictional_pressure_kpa",
            "frictional_force_kn",
            "end_bearing_force_kn",
            "end_bearing_pressure_kpa",
            "second_order_moment_kn_m",
            "axial_displacement_m",
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.zeros(count))
        for name, value in vars(self).items():
            if name in {"stratum", "spring_state"}:
                if len(value) != count:
                    raise ValueError(f"{name} length does not match node_number")
                continue
            array = np.asarray(value)
            if array.ndim != 1 or len(array) != count:
                raise ValueError(f"{name} must be a one-dimensional per-node array")

    @property
    def count(self) -> int:
        return len(self.node_number)

    @property
    def moment_kn_m(self) -> FloatArray:
        """Representative moment, using exact end faces at the two boundaries."""

        stacked = np.vstack((self.moment_above_kn_m, self.moment_below_kn_m))
        valid = np.sum(np.isfinite(stacked), axis=0)
        total = np.nansum(stacked, axis=0)
        result = np.divide(total, valid, out=np.full(self.count, np.nan), where=valid > 0)
        boundary = np.asarray(self.boundary_moment_kn_m)
        result[np.isfinite(boundary)] = boundary[np.isfinite(boundary)]
        return result

    @property
    def shear_kn(self) -> FloatArray:
        """Representative shear, using exact end faces at the two boundaries."""

        stacked = np.vstack((self.shear_above_kn, self.shear_below_kn))
        valid = np.sum(np.isfinite(stacked), axis=0)
        total = np.nansum(stacked, axis=0)
        result = np.divide(total, valid, out=np.full(self.count, np.nan), where=valid > 0)
        boundary = np.asarray(self.boundary_shear_kn)
        result[np.isfinite(boundary)] = boundary[np.isfinite(boundary)]
        return result

    def extrema(self) -> tuple[Extremum, ...]:
        """Return min/max records for the six physical output variables."""

        scalar_fields = (
            ("Soil pressure", self.soil_pressure_kpa),
            ("Soil force", self.soil_force_kn),
            ("Displacement", self.displacement_m),
            ("Rotation", self.rotation_rad),
        )
        records: list[Extremum] = []
        for label, values in scalar_fields:
            records.extend(self._field_extrema(label, (("node", values),)))
        records.extend(
            self._field_extrema(
                "Bending moment",
                (
                    ("above", self.moment_above_kn_m),
                    ("below", self.moment_below_kn_m),
                    ("end boundary", self.boundary_moment_kn_m),
                ),
            )
        )
        records.extend(
            self._field_extrema(
                "Shear force",
                (
                    ("above", self.shear_above_kn),
                    ("below", self.shear_below_kn),
                    ("end boundary", self.boundary_shear_kn),
                ),
            )
        )
        return tuple(records)

    def _field_extrema(
        self, label: str, faces: tuple[tuple[str, FloatArray], ...]
    ) -> tuple[Extremum, Extremum]:
        candidates = [
            (float(value), index, face)
            for face, values in faces
            for index, value in enumerate(values)
            if np.isfinite(value)
        ]
        if not candidates:
            nan_record = Extremum(label, "minimum", float("nan"), 0, float("nan"))
            return nan_record, replace(nan_record, kind="maximum")
        minimum = min(candidates, key=lambda item: item[0])
        maximum = max(candidates, key=lambda item: item[0])

        def record(kind: str, item: tuple[float, int, str]) -> Extremum:
            value, index, face = item
            return Extremum(
                variable=label,
                kind=kind,
                value=value,
                node_number=int(self.node_number[index]),
                level_m=float(self.level_m[index]),
                face=face,
            )

        return record("minimum", minimum), record("maximum", maximum)

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index in range(self.count):
            rows.append(
                {
                    "node": int(self.node_number[index]),
                    "level_m": float(self.level_m[index]),
                    "depth_below_head_m": float(self.depth_below_head_m[index]),
                    "depth_below_ground_m": float(self.depth_below_ground_m[index]),
                    "stratum": self.stratum[index],
                    "effective_stress_kpa": _json_number(self.effective_stress_kpa[index]),
                    "kq": _json_number(self.kq[index]),
                    "kc": _json_number(self.kc[index]),
                    "spring_stiffness_kn_per_m": float(self.spring_stiffness_kn_per_m[index]),
                    "plastic_limit_kn": float(self.plastic_limit_kn[index]),
                    "soil_force_kn": float(self.soil_force_kn[index]),
                    "soil_pressure_kpa": _json_number(self.soil_pressure_kpa[index]),
                    "displacement_m": float(self.displacement_m[index]),
                    "rotation_rad": float(self.rotation_rad[index]),
                    "moment_above_kn_m": _json_number(self.moment_above_kn_m[index]),
                    "moment_below_kn_m": _json_number(self.moment_below_kn_m[index]),
                    "shear_above_kn": _json_number(self.shear_above_kn[index]),
                    "shear_below_kn": _json_number(self.shear_below_kn[index]),
                    "boundary_moment_kn_m": _json_number(self.boundary_moment_kn_m[index]),
                    "boundary_shear_kn": _json_number(self.boundary_shear_kn[index]),
                    "yielded_fraction": float(self.yielded_fraction[index]),
                    "spring_state": self.spring_state[index],
                    "axial_force_kn": float(self.axial_force_kn[index]),
                    "frictional_pressure_kpa": float(self.frictional_pressure_kpa[index]),
                    "frictional_force_kn": float(self.frictional_force_kn[index]),
                    "end_bearing_force_kn": float(self.end_bearing_force_kn[index]),
                    "end_bearing_pressure_kpa": float(self.end_bearing_pressure_kpa[index]),
                    "second_order_moment_kn_m": float(self.second_order_moment_kn_m[index]),
                }
            )
        return rows


@dataclass(frozen=True)
class SoilComponentResult:
    node_number: int
    level_m: float
    layer_name: str
    tributary_length_m: float
    stiffness_kn_per_m: float
    plastic_limit_kn: float
    resistance_kn: float
    soil_force_kn: float
    state: str

    def to_dict(self) -> dict[str, Any]:
        return vars(self).copy()


@dataclass(frozen=True)
class RestraintCheck:
    name: str
    node_number: int
    level_m: float
    displacement_m: float
    rotation_rad: float
    lateral_force_kn: float
    rotational_moment_kn_m: float
    displacement_utilisation: float | None
    rotation_utilisation: float | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return vars(self).copy()


@dataclass(frozen=True)
class HeadRestraintResult:
    enabled: bool
    rotational_stiffness_kn_m_per_rad: float
    imbalance_ratio: float
    evaluations: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return vars(self).copy()


@dataclass(frozen=True)
class AnalysisDiagnostics:
    converged: bool
    nonlinear_iterations: int
    total_nonlinear_iterations: int
    active_set_changes: int
    relative_equilibrium_error: float
    absolute_equivalent_force_residual_kn: float
    constitutive_error_kn: float
    prescribed_dof_error: float
    scaled_condition_number: float
    global_force_imbalance_kn: float
    global_moment_imbalance_kn_m: float
    mesh_error_estimate: float | None
    boundary_condition_statement: str
    warnings: tuple[str, ...] = ()
    second_order_iterations: int = 0
    axial_load_steps: int = 0
    moment_field_relative_error: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        result = vars(self).copy()
        result["warnings"] = list(self.warnings)
        return result


@dataclass(frozen=True)
class AnalysisResult:
    """Complete analysis output independent of any particular renderer."""

    case: AnalysisInput
    nodes: NodeResults
    soil_components: tuple[SoilComponentResult, ...]
    restraint_checks: tuple[RestraintCheck, ...]
    head_restraint: HeadRestraintResult
    diagnostics: AnalysisDiagnostics
    displacement_vector: FloatArray
    flexural_rigidity_kn_m2: float
    element_flexural_rigidity_kn_m2: FloatArray | None = None
    case_label: str = "Lateral loads only"
    second_order_direction: int = 0
    directional_cases: tuple[AnalysisResult, ...] = ()
    load_step_history: tuple[dict[str, Any], ...] = ()

    @property
    def extrema(self) -> tuple[Extremum, ...]:
        return self.nodes.extrema()

    def to_dict(self, *, include_input: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "summary": {
                "software": "Lateral Pile Analyser",
                "software_version": __version__,
                "job_number": self.case.general.job_number,
                "title": self.case.general.title,
                "node_count": self.nodes.count,
                "case_label": self.case_label,
                "second_order_direction": self.second_order_direction,
                "end_bearing_force_kn": float(self.nodes.end_bearing_force_kn[-1]),
                "end_bearing_pressure_kpa": float(self.nodes.end_bearing_pressure_kpa[-1]),
            },
            "diagnostics": self.diagnostics.to_dict(),
            "head_restraint": self.head_restraint.to_dict(),
            "extrema": [item.to_dict() for item in self.extrema],
            "nodes": self.nodes.to_rows(),
            "soil_components": [item.to_dict() for item in self.soil_components],
            "restraints": [item.to_dict() for item in self.restraint_checks],
        }
        payload["load_step_history"] = list(self.load_step_history)
        if self.element_flexural_rigidity_kn_m2 is not None:
            payload["element_flexural_rigidity_kn_m2"] = [
                float(value) for value in np.asarray(self.element_flexural_rigidity_kn_m2, dtype=float)
            ]
        if self.directional_cases:
            payload["directional_cases"] = [
                item.to_dict(include_input=False) for item in self.directional_cases
            ]
        if include_input:
            payload["input"] = self.case.to_dict()
        return payload


__all__ = [
    "AnalysisDiagnostics",
    "AnalysisResult",
    "Extremum",
    "HeadRestraintResult",
    "NodeResults",
    "RestraintCheck",
    "SoilComponentResult",
]
