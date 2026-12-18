"""Validated input models for elasto-plastic lateral pile analysis.

The coordinate system uses Ordnance Datum elevations in metres (mOD):
higher levels are numerically greater and depth increases downward.  Public
field names carry their SI units (kN, m, kPa, MPa, and radians) to prevent the
unit ambiguity that is especially hazardous in geotechnical calculations.
"""

from __future__ import annotations

import json
import math
import types
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import (
    Any,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from .materials import (
    ConcreteMaterial,
    SteelMaterial,
    get_concrete,
    get_steel,
)
from .central_bars import GEWI_PLUS, central_type

_T = TypeVar("_T", bound="SerializableModel")
_NONE_TYPE = type(None)
_LEVEL_TOLERANCE_M = 1.0e-9
_UNION_ORIGINS = (Union,)
if hasattr(types, "UnionType"):  # Python 3.10+ ``X | Y`` runtime unions.
    _UNION_ORIGINS += (types.UnionType,)


def _finite_real(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be finite")
    return converted


def _nonnegative_real(value: object, field_name: str) -> float:
    converted = _finite_real(value, field_name)
    if converted < 0:
        raise ValueError(f"{field_name} must be greater than or equal to zero")
    return converted


def _positive_real(value: object, field_name: str) -> float:
    converted = _finite_real(value, field_name)
    if converted <= 0:
        raise ValueError(f"{field_name} must be greater than zero")
    return converted


def _positive_int(value: object, field_name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    return value


def _required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    return stripped


def _optional_real(value: object | None, field_name: str) -> float | None:
    return None if value is None else _finite_real(value, field_name)


def _encode_value(value: Any) -> Any:
    if isinstance(value, SerializableModel):
        return {
            item.name: _encode_value(getattr(value, item.name))
            for item in fields(value)
            if item.init
        }
    if isinstance(value, (tuple, list)):
        return [_encode_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _encode_value(item) for key, item in value.items()}
    return value


def _decode_value(annotation: Any, value: Any, path: str) -> Any:
    """Decode nested dataclasses while leaving validation to their constructors."""

    origin = get_origin(annotation)
    arguments = get_args(annotation)

    if origin in _UNION_ORIGINS:
        if value is None and _NONE_TYPE in arguments:
            return None
        choices = tuple(item for item in arguments if item is not _NONE_TYPE)
        if len(choices) == 1:
            return _decode_value(choices[0], value, path)
        return value

    if origin in (tuple, list):
        if not isinstance(value, (tuple, list)):
            raise TypeError(f"{path} must be an array")
        item_type = arguments[0] if arguments else Any
        decoded = [
            _decode_value(item_type, item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
        return tuple(decoded) if origin is tuple else decoded

    if isinstance(annotation, type) and issubclass(annotation, SerializableModel):
        return _construct_from_mapping(annotation, value, path)

    # JSON has only one numeric syntax.  Accept integer JSON values for float
    # fields, but reject booleans (which subclass int in Python).
    if annotation is float:
        return _finite_real(value, path)
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{path} must be an integer")
        return value
    if annotation is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{path} must be a boolean")
        return value
    if annotation is str:
        if not isinstance(value, str):
            raise TypeError(f"{path} must be a string")
        return value
    return value


def _construct_from_mapping(cls: type[_T], data: Any, path: str) -> _T:
    if not isinstance(data, Mapping):
        raise TypeError(f"{path} must be a JSON object/mapping")

    model_fields = {item.name: item for item in fields(cls) if item.init}
    unknown = sorted(set(data) - set(model_fields))
    if unknown:
        raise ValueError(f"{path} contains unknown field(s): {', '.join(unknown)}")

    missing = [
        name
        for name, item in model_fields.items()
        if name not in data and item.default is MISSING and item.default_factory is MISSING
    ]
    if missing:
        raise ValueError(f"{path} is missing required field(s): {', '.join(missing)}")

    annotations = get_type_hints(cls)
    kwargs = {
        name: _decode_value(annotations[name], data[name], f"{path}.{name}")
        for name in model_fields
        if name in data
    }
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{path}: {exc}") from exc


class SerializableModel:
    """Mixin providing strict dictionary and JSON round-tripping."""

    def to_dict(self) -> dict[str, Any]:
        return _encode_value(self)

    @classmethod
    def from_dict(cls: type[_T], data: Mapping[str, Any]) -> _T:
        return _construct_from_mapping(cls, data, cls.__name__)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls: type[_T], text: str | bytes | bytearray) -> _T:
        if not isinstance(text, (str, bytes, bytearray)):
            raise TypeError("JSON input must be str, bytes, or bytearray")
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc.msg}") from exc
        return cls.from_dict(decoded)

    def to_json_file(self, path: str | Path, *, indent: int | None = 2) -> None:
        Path(path).write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")

    @classmethod
    def from_json_file(cls: type[_T], path: str | Path) -> _T:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class GeneralData(SerializableModel):
    """Project metadata and numerical-analysis controls."""

    job_number: str = "LP-001"
    title: str = "Laterally loaded pile"
    user_initials: str = "XX"
    soil_stiffness_factor: float = 0.8
    max_nodes: int = 401
    max_node_spacing_m: float = 0.25
    max_iterations: int = 60
    convergence_tolerance: float = 1.0e-6
    head_restraint: bool = False
    max_head_restraint_iterations: int = 30
    max_head_restraint_rotational_stiffness_kn_m_per_rad: float = 5_000_000.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_number", _required_text(self.job_number, "job_number"))
        object.__setattr__(self, "title", _required_text(self.title, "title"))
        object.__setattr__(
            self, "user_initials", _required_text(self.user_initials, "user_initials")
        )
        object.__setattr__(
            self,
            "soil_stiffness_factor",
            _positive_real(self.soil_stiffness_factor, "soil_stiffness_factor"),
        )
        object.__setattr__(
            self, "max_nodes", _positive_int(self.max_nodes, "max_nodes", minimum=2)
        )
        object.__setattr__(
            self,
            "max_node_spacing_m",
            _positive_real(self.max_node_spacing_m, "max_node_spacing_m"),
        )
        object.__setattr__(
            self, "max_iterations", _positive_int(self.max_iterations, "max_iterations")
        )
        object.__setattr__(
            self,
            "convergence_tolerance",
            _positive_real(self.convergence_tolerance, "convergence_tolerance"),
        )
        if not isinstance(self.head_restraint, bool):
            raise TypeError("head_restraint must be a boolean")
        object.__setattr__(
            self,
            "max_head_restraint_iterations",
            _positive_int(
                self.max_head_restraint_iterations,
                "max_head_restraint_iterations",
            ),
        )
        object.__setattr__(
            self,
            "max_head_restraint_rotational_stiffness_kn_m_per_rad",
            _positive_real(
                self.max_head_restraint_rotational_stiffness_kn_m_per_rad,
                "max_head_restraint_rotational_stiffness_kn_m_per_rad",
            ),
        )


@dataclass(frozen=True)
class SoilLayer(SerializableModel):
    """A contiguous soil stratum, with strength varying from its top level.

    ``friction_angle_deg`` is limited to 0--60 degrees, matching the published
    applicability range of the Brinch Hansen coefficient implementation.
    """

    name: str
    top_level_m: float
    bottom_level_m: float
    undrained_shear_strength_at_top_kpa: float
    undrained_shear_strength_gradient_kpa_per_m: float
    lateral_modulus_mpa: float
    friction_angle_deg: float
    unit_weight_kn_m3: float
    shaft_beta: float | None = None  # Funnel layer-specific interface coefficient

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _required_text(self.name, "name"))
        for field_name in ("top_level_m", "bottom_level_m"):
            object.__setattr__(
                self, field_name, _finite_real(getattr(self, field_name), field_name)
            )
        if self.top_level_m <= self.bottom_level_m:
            raise ValueError("top_level_m must be greater than bottom_level_m")
        object.__setattr__(
            self,
            "undrained_shear_strength_at_top_kpa",
            _nonnegative_real(
                self.undrained_shear_strength_at_top_kpa,
                "undrained_shear_strength_at_top_kpa",
            ),
        )
        object.__setattr__(
            self,
            "undrained_shear_strength_gradient_kpa_per_m",
            _finite_real(
                self.undrained_shear_strength_gradient_kpa_per_m,
                "undrained_shear_strength_gradient_kpa_per_m",
            ),
        )
        object.__setattr__(
            self,
            "lateral_modulus_mpa",
            _positive_real(self.lateral_modulus_mpa, "lateral_modulus_mpa"),
        )
        angle = _finite_real(self.friction_angle_deg, "friction_angle_deg")
        if not 0 <= angle <= 60:
            raise ValueError("friction_angle_deg must be in the range [0, 60]")
        object.__setattr__(self, "friction_angle_deg", angle)
        object.__setattr__(
            self,
            "unit_weight_kn_m3",
            _positive_real(self.unit_weight_kn_m3, "unit_weight_kn_m3"),
        )
        if self.undrained_shear_strength_kpa(self.bottom_level_m) < 0:
            raise ValueError(
                "undrained shear strength gradient makes strength negative at layer base"
            )

    @property
    def thickness_m(self) -> float:
        return self.top_level_m - self.bottom_level_m

    def contains_level(self, level_m: float) -> bool:
        level = _finite_real(level_m, "level_m")
        return (
            self.bottom_level_m - _LEVEL_TOLERANCE_M
            <= level
            <= self.top_level_m + _LEVEL_TOLERANCE_M
        )

    def depth_below_top_m(self, level_m: float) -> float:
        level = _finite_real(level_m, "level_m")
        if not self.contains_level(level):
            raise ValueError(f"level {level:g} m is outside soil layer {self.name!r}")
        return min(max(self.top_level_m - level, 0.0), self.thickness_m)

    def undrained_shear_strength_kpa(self, level_m: float) -> float:
        depth_m = self.top_level_m - _finite_real(level_m, "level_m")
        return (
            self.undrained_shear_strength_at_top_kpa
            + self.undrained_shear_strength_gradient_kpa_per_m * depth_m
        )


@dataclass(frozen=True)
class SoilProfile(SerializableModel):
    """Ordered, gap-free strata and surface surcharge in kPa."""

    layers: tuple[SoilLayer, ...]
    surcharge_kpa: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.layers, (tuple, list)):
            raise TypeError("layers must be a sequence of SoilLayer objects")
        normalized = tuple(self.layers)
        if not normalized:
            raise ValueError("layers must contain at least one soil layer")
        if not all(isinstance(layer, SoilLayer) for layer in normalized):
            raise TypeError("every item in layers must be a SoilLayer")
        for upper, lower in zip(normalized, normalized[1:], strict=False):
            if not math.isclose(
                upper.bottom_level_m,
                lower.top_level_m,
                rel_tol=0.0,
                abs_tol=_LEVEL_TOLERANCE_M,
            ):
                raise ValueError(
                    "soil layers must be ordered from top to bottom and share "
                    f"boundaries; {upper.name!r} ends at {upper.bottom_level_m:g} mOD "
                    f"but {lower.name!r} starts at {lower.top_level_m:g} mOD"
                )
        object.__setattr__(self, "layers", normalized)
        object.__setattr__(
            self, "surcharge_kpa", _nonnegative_real(self.surcharge_kpa, "surcharge_kpa")
        )

    @property
    def number_of_layers(self) -> int:
        return len(self.layers)

    @property
    def top_level_m(self) -> float:
        return self.layers[0].top_level_m

    @property
    def bottom_level_m(self) -> float:
        return self.layers[-1].bottom_level_m

    def layer_at_level(self, level_m: float) -> SoilLayer:
        """Return the layer at a level; an interface belongs to the lower layer."""

        level = _finite_real(level_m, "level_m")
        for index, layer in enumerate(self.layers):
            above_base = level > layer.bottom_level_m + _LEVEL_TOLERANCE_M
            is_last_base = index == len(self.layers) - 1 and (
                level >= layer.bottom_level_m - _LEVEL_TOLERANCE_M
            )
            if level <= layer.top_level_m + _LEVEL_TOLERANCE_M and (above_base or is_last_base):
                return layer
        raise ValueError(
            f"level {level:g} m lies outside the soil profile "
            f"[{self.bottom_level_m:g}, {self.top_level_m:g}] mOD"
        )


@dataclass(frozen=True)
class MaterialSelection(SerializableModel):
    """Selected grades and available reinforcement bar diameters in mm."""

    concrete_grade: str = "C30/37"
    steel_grade: str = "B500B"
    main_bar_diameters_mm: tuple[float, ...] = (16.0, 20.0, 25.0, 32.0, 40.0)
    shear_bar_diameters_mm: tuple[float, ...] = (8.0, 10.0, 12.0, 16.0)

    def __post_init__(self) -> None:
        concrete = get_concrete(self.concrete_grade)
        steel = get_steel(self.steel_grade)
        object.__setattr__(self, "concrete_grade", concrete.name)
        object.__setattr__(self, "steel_grade", steel.name)
        for field_name in ("main_bar_diameters_mm", "shear_bar_diameters_mm"):
            raw_values = getattr(self, field_name)
            if not isinstance(raw_values, (tuple, list)) or not raw_values:
                raise ValueError(f"{field_name} must contain at least one diameter")
            diameters = tuple(
                _positive_real(value, f"{field_name}[{index}]")
                for index, value in enumerate(raw_values)
            )
            if len(set(diameters)) != len(diameters):
                raise ValueError(f"{field_name} must not contain duplicate diameters")
            object.__setattr__(self, field_name, diameters)

    @property
    def concrete(self) -> ConcreteMaterial:
        return get_concrete(self.concrete_grade)

    @property
    def steel(self) -> SteelMaterial:
        return get_steel(self.steel_grade)


@dataclass(frozen=True)
class PileData(SerializableModel):
    """Solid circular pile geometry in metres and datum levels."""

    head_level_m: float = 0.0
    toe_level_m: float = -15.0
    diameter_m: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "head_level_m", _finite_real(self.head_level_m, "head_level_m")
        )
        object.__setattr__(self, "toe_level_m", _finite_real(self.toe_level_m, "toe_level_m"))
        object.__setattr__(self, "diameter_m", _positive_real(self.diameter_m, "diameter_m"))
        if self.head_level_m <= self.toe_level_m:
            raise ValueError("head_level_m must be greater than toe_level_m")

    @property
    def length_m(self) -> float:
        return self.head_level_m - self.toe_level_m

    @property
    def cross_section_area_m2(self) -> float:
        return math.pi * self.diameter_m**2 / 4.0

    @property
    def second_moment_of_area_m4(self) -> float:
        return math.pi * self.diameter_m**4 / 64.0


@dataclass(frozen=True)
class GroundwaterData(SerializableModel):
    """Hydrostatic groundwater definition using mOD levels and kPa pressure."""

    water_level_m: float = 0.0
    pressure_at_water_level_kpa: float = 0.0
    water_unit_weight_kn_m3: float = 9.81

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "water_level_m", _finite_real(self.water_level_m, "water_level_m")
        )
        object.__setattr__(
            self,
            "pressure_at_water_level_kpa",
            _nonnegative_real(self.pressure_at_water_level_kpa, "pressure_at_water_level_kpa"),
        )
        object.__setattr__(
            self,
            "water_unit_weight_kn_m3",
            _positive_real(self.water_unit_weight_kn_m3, "water_unit_weight_kn_m3"),
        )

    def pressure_kpa(self, level_m: float) -> float:
        level = _finite_real(level_m, "level_m")
        if level > self.water_level_m:
            return 0.0
        return self.pressure_at_water_level_kpa + self.water_unit_weight_kn_m3 * (
            self.water_level_m - level
        )


@dataclass(frozen=True)
class LoadData(SerializableModel):
    """A point load with one lateral and one rotational control quantity.

    Exactly one of ``lateral_force_kn`` and ``lateral_displacement_m`` must be
    supplied, and exactly one of ``moment_kn_m`` and ``rotation_rad`` must be
    supplied.  A numeric zero counts as supplied.
    """

    level_m: float = 0.0
    # A non-zero default makes a newly initialised case immediately useful as
    # a worked example in both the command-line and browser interfaces.
    lateral_force_kn: float | None = 300.0
    lateral_displacement_m: float | None = None
    moment_kn_m: float | None = 0.0
    rotation_rad: float | None = None
    name: str = "Pile-head lateral load"
    # ``design`` means the entered force/moment is already factored.  ``permanent``
    # and ``variable`` are characteristic Eurocode actions and are factored by
    # the global action factors stored with the vertical-load inputs.
    action_type: str = "design"
    combination_factor_psi0: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "level_m", _finite_real(self.level_m, "level_m"))
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        object.__setattr__(self, "name", self.name.strip())
        action_type = str(self.action_type).strip().casefold()
        if action_type not in {"design", "permanent", "variable"}:
            raise ValueError("action_type must be 'design', 'permanent' or 'variable'")
        object.__setattr__(self, "action_type", action_type)
        psi0 = _nonnegative_real(self.combination_factor_psi0, "combination_factor_psi0")
        if psi0 > 1.0 + 1.0e-12:
            raise ValueError("combination_factor_psi0 must not exceed 1.0")
        object.__setattr__(self, "combination_factor_psi0", psi0)
        for field_name in (
            "lateral_force_kn",
            "lateral_displacement_m",
            "moment_kn_m",
            "rotation_rad",
        ):
            object.__setattr__(
                self,
                field_name,
                _optional_real(getattr(self, field_name), field_name),
            )
        if (self.lateral_force_kn is None) == (self.lateral_displacement_m is None):
            raise ValueError(
                "exactly one of lateral_force_kn and lateral_displacement_m must be set"
            )
        if (self.moment_kn_m is None) == (self.rotation_rad is None):
            raise ValueError("exactly one of moment_kn_m and rotation_rad must be set")

    @property
    def is_force_controlled(self) -> bool:
        return self.lateral_force_kn is not None

    @property
    def is_moment_controlled(self) -> bool:
        return self.moment_kn_m is not None

    def uls_factor(self, vertical: "VerticalLoadData") -> float:
        """Return the ULS factor for an entered lateral force/moment action.

        The entered direction is treated as adverse.  ``design`` values are
        already factored; characteristic permanent actions use gamma_G, while
        characteristic variable actions use gamma_Q * psi_0.
        """
        if self.action_type == "design":
            return 1.0
        if self.action_type == "permanent":
            return float(vertical.gamma_g_unfavourable)
        return float(vertical.gamma_q_unfavourable * self.combination_factor_psi0)


@dataclass(frozen=True)
class VerticalLoadData(SerializableModel):
    """Axial action inputs; compression is positive.

    ``input_basis`` is ``"design"`` when the entered range is already NEd, or
    ``"characteristic"`` when permanent/variable actions are entered separately
    and the UK persistent/transient action factors are applied automatically.
    Pile self-weight is always treated as a distributed permanent body action.
    Legacy ``axial_force_kn`` and min/max fields are retained for old JSON files.
    """

    axial_force_kn: float = 0.0
    min_axial_compressive_load_kn: float | None = None
    max_axial_compressive_load_kn: float | None = None
    eccentricity_m: float = 0.0
    load_increments: int = 10

    input_basis: str = "design"
    permanent_axial_load_kn: float = 0.0
    min_variable_axial_load_kn: float = 0.0
    max_variable_axial_load_kn: float = 0.0
    gamma_g_unfavourable: float = 1.35
    gamma_g_favourable: float = 1.00
    gamma_q_unfavourable: float = 1.50
    include_pile_self_weight: bool = True
    concrete_unit_weight_kn_m3: float = 25.0
    # Internal action-case factor; normally generated by design_action_cases().
    self_weight_factor: float = 1.35

    def __post_init__(self) -> None:
        basis = str(self.input_basis).strip().casefold()
        if basis not in {"design", "characteristic"}:
            raise ValueError("input_basis must be 'design' or 'characteristic'")
        object.__setattr__(self, "input_basis", basis)

        axial = _finite_real(self.axial_force_kn, "axial_force_kn")
        explicit_range = (
            self.min_axial_compressive_load_kn is not None
            or self.max_axial_compressive_load_kn is not None
        )
        minimum = axial if self.min_axial_compressive_load_kn is None else _finite_real(
            self.min_axial_compressive_load_kn, "min_axial_compressive_load_kn"
        )
        maximum = axial if self.max_axial_compressive_load_kn is None else _finite_real(
            self.max_axial_compressive_load_kn, "max_axial_compressive_load_kn"
        )
        if minimum > maximum:
            raise ValueError(
                "min_axial_compressive_load_kn must be less than or equal to "
                "max_axial_compressive_load_kn"
            )
        object.__setattr__(self, "axial_force_kn", maximum if explicit_range else axial)
        object.__setattr__(self, "min_axial_compressive_load_kn", minimum)
        object.__setattr__(self, "max_axial_compressive_load_kn", maximum)
        object.__setattr__(self, "eccentricity_m", _finite_real(self.eccentricity_m, "eccentricity_m"))
        object.__setattr__(self, "load_increments", _positive_int(self.load_increments, "load_increments"))

        for name in (
            "permanent_axial_load_kn", "min_variable_axial_load_kn",
            "max_variable_axial_load_kn",
        ):
            object.__setattr__(self, name, _finite_real(getattr(self, name), name))
        if self.min_variable_axial_load_kn > self.max_variable_axial_load_kn:
            raise ValueError("min_variable_axial_load_kn cannot exceed max_variable_axial_load_kn")
        for name in (
            "gamma_g_unfavourable", "gamma_g_favourable",
            "gamma_q_unfavourable", "concrete_unit_weight_kn_m3",
        ):
            object.__setattr__(self, name, _positive_real(getattr(self, name), name))
        # Zero is used internally when self-weight is disabled for an action case.
        object.__setattr__(
            self, "self_weight_factor",
            _nonnegative_real(self.self_weight_factor, "self_weight_factor"),
        )
        if not isinstance(self.include_pile_self_weight, bool):
            raise TypeError("include_pile_self_weight must be a boolean")

    @property
    def axial_load_cases_kn(self) -> tuple[float, ...]:
        """Legacy signed head-action endpoints, without self-weight."""
        minimum = float(self.min_axial_compressive_load_kn)
        maximum = float(self.max_axial_compressive_load_kn)
        if math.isclose(minimum, maximum, rel_tol=0.0, abs_tol=1.0e-12):
            return (minimum,)
        return (minimum, maximum)

    def design_action_cases(self) -> tuple[tuple[float, float, str], ...]:
        """Return governing head NEd, pile-self-weight factor and case label.

        Compression is positive.  In characteristic mode, permanent and
        variable head actions are combined using the stored UK persistent/
        transient factors.  Variable action may be absent (Qk=0), so the two
        signed envelope endpoints are selected from Qk,min, 0 and Qk,max.

        Pile self-weight is an independent positive permanent action: it uses
        gamma_G,fav for the minimum-compression / maximum-tension endpoint and
        gamma_G,unfav for the maximum-compression endpoint.
        """
        if self.input_basis == "design":
            lo = float(self.min_axial_compressive_load_kn)
            hi = float(self.max_axial_compressive_load_kn)
            lo_label = "entered design head action NEd,min"
            hi_label = "entered design head action NEd,max"
        else:
            g = float(self.permanent_axial_load_kn)
            candidates: list[tuple[float, str]] = []
            for gg, gname in (
                (self.gamma_g_favourable, "gamma_G,fav"),
                (self.gamma_g_unfavourable, "gamma_G,unfav"),
            ):
                for q, qname in (
                    (self.min_variable_axial_load_kn, "Qk,min"),
                    (0.0, "Qk=0"),
                    (self.max_variable_axial_load_kn, "Qk,max"),
                ):
                    ned = gg * g + self.gamma_q_unfavourable * q
                    candidates.append(
                        (ned, f"{gname}*Gk + gamma_Q*{qname}")
                    )
            lo, lo_label = min(candidates, key=lambda item: item[0])
            hi, hi_label = max(candidates, key=lambda item: item[0])

        if self.include_pile_self_weight:
            sw_lo = float(self.gamma_g_favourable)
            sw_hi = float(self.gamma_g_unfavourable)
            lo_sw_label = f"pile self-weight gamma_G={sw_lo:g} (favourable)"
            hi_sw_label = f"pile self-weight gamma_G={sw_hi:g} (unfavourable)"
        else:
            # The factor is immaterial when the body action is disabled; using
            # the same zero marker allows identical head-action endpoints to
            # collapse to one analysis case.
            sw_lo = sw_hi = 0.0
            lo_sw_label = hi_sw_label = "pile self-weight disabled"

        cases = [
            (float(lo), sw_lo, f"{lo_label}; {lo_sw_label}"),
            (float(hi), sw_hi, f"{hi_label}; {hi_sw_label}"),
        ]
        unique: list[tuple[float, float, str]] = []
        for item in cases:
            if not any(
                math.isclose(item[0], old[0], abs_tol=1e-12, rel_tol=0.0)
                and math.isclose(item[1], old[1], abs_tol=1e-12, rel_tol=0.0)
                for old in unique
            ):
                unique.append(item)
        return tuple(unique)



@dataclass(frozen=True)
class AxialDepthCandidateData(SerializableModel):
    """One candidate pile diameter and the maximum bored length permitted for it."""

    diameter_mm: float = 600.0
    max_bored_depth_m: float = 50.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "diameter_mm", _positive_real(self.diameter_mm, "diameter_mm"))
        object.__setattr__(
            self, "max_bored_depth_m",
            _positive_real(self.max_bored_depth_m, "max_bored_depth_m")
        )


def _default_axial_depth_candidates() -> tuple[AxialDepthCandidateData, ...]:
    return tuple(
        AxialDepthCandidateData(diameter_mm=value, max_bored_depth_m=50.0)
        for value in (300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0)
    )


@dataclass(frozen=True)
class AxialDepthOptimisationData(SerializableModel):
    """Pure geotechnical search for minimum bored length by candidate diameter.

    This optimiser deliberately ignores lateral response, RC resistance and all
    other structural constraints.  It uses the selected axial geotechnical
    resistance method and all factored axial action endpoints, including pile
    self-weight where enabled.
    """

    enabled: bool = False
    candidates: tuple[AxialDepthCandidateData, ...] = field(
        default_factory=_default_axial_depth_candidates
    )
    minimum_search_depth_m: float = 0.5
    coarse_step_m: float = 0.5
    refinement_step_m: float = 0.05
    structural_length_step_m: float = 0.25
    compare_materials: bool = False
    concrete_price_gbp_m3: float = 150.0
    steel_price_gbp_kg: float = 1.50
    threadbar_price_gbp_kg: float = 4.0
    concrete_a1a3_kgco2e_m3: float = 300.0
    steel_a1a3_kgco2e_kg: float = 0.68
    threadbar_a1a3_kgco2e_kg: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if not isinstance(self.compare_materials, bool):
            raise TypeError("compare_materials must be a boolean")
        raw = self.candidates
        if not isinstance(raw, (tuple, list)) or not raw:
            raise ValueError("candidates must contain at least one diameter")
        candidates = tuple(raw)
        if not all(isinstance(item, AxialDepthCandidateData) for item in candidates):
            raise TypeError("every axial depth candidate must be AxialDepthCandidateData")
        diameters = [round(item.diameter_mm, 9) for item in candidates]
        if len(set(diameters)) != len(diameters):
            raise ValueError("axial depth candidate diameters must be unique")
        object.__setattr__(self, "candidates", candidates)
        for name in ("minimum_search_depth_m", "coarse_step_m", "refinement_step_m",
                     "structural_length_step_m"):
            object.__setattr__(self, name, _positive_real(getattr(self, name), name))
        if self.structural_length_step_m < 0.01:
            raise ValueError("structural_length_step_m must be at least 0.01 m")
        if self.refinement_step_m > self.coarse_step_m + 1.0e-12:
            raise ValueError("refinement_step_m cannot exceed coarse_step_m")
        for name in ("concrete_price_gbp_m3", "steel_price_gbp_kg", "threadbar_price_gbp_kg",
                     "concrete_a1a3_kgco2e_m3", "steel_a1a3_kgco2e_kg",
                     "threadbar_a1a3_kgco2e_kg"):
            object.__setattr__(self, name, _positive_real(getattr(self, name), name))


@dataclass(frozen=True)
class AxialDesignData(SerializableModel):
    """Geotechnical axial capacity and t-z/q-z load-transfer controls."""

    enabled: bool = True
    capacity_approach: str = "ec7_uk"  # ultimate/working_load/design_resistance/ec7_uk
    shaft_method: str = "auto"  # auto/alpha/beta/earth_pressure/specified
    base_method: str = "auto"    # auto/nc/nq/specified
    alpha: float = 0.5
    beta: float = 0.25
    earth_pressure_k: float = 0.7
    interface_friction_angle_deg: float = 25.0
    specified_shaft_stress_kpa: float = 50.0
    shaft_limit_kpa: float | None = None
    nc: float = 9.0
    nq: float | None = None
    specified_base_stress_kpa: float = 1000.0
    base_limit_kpa: float | None = None
    tension_shaft_factor: float = 1.0
    shaft_mobilisation_m: float = 0.005
    base_mobilisation_m: float = 0.02
    pile_type: str = "cfa"  # bored/cfa/driven
    resistance_set: str = "R4"
    sls_verified: bool = False
    model_factor: float = 1.4
    model_factor_tension: float = 1.4
    global_factor_compression: float = 2.5
    shaft_factor_compression: float = 1.5
    base_factor_compression: float = 2.0
    shaft_factor_tension: float = 2.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool): raise TypeError("enabled must be boolean")
        if self.capacity_approach not in {"ultimate","working_load","design_resistance","ec7_uk"}:
            raise ValueError("invalid capacity_approach")
        if self.shaft_method not in {"auto","alpha","beta","earth_pressure","specified"}:
            raise ValueError("invalid shaft_method")
        if self.base_method not in {"auto","nc","nq","specified"}: raise ValueError("invalid base_method")
        if self.pile_type not in {"bored","cfa","driven"}: raise ValueError("invalid pile_type")
        if self.resistance_set not in {"R1","R4"}: raise ValueError("resistance_set must be R1 or R4")
        if not isinstance(self.sls_verified,bool): raise TypeError("sls_verified must be boolean")
        for name in ("alpha","beta","earth_pressure_k","specified_shaft_stress_kpa","nc",
                     "specified_base_stress_kpa","tension_shaft_factor","shaft_mobilisation_m",
                     "base_mobilisation_m","model_factor","model_factor_tension",
                     "global_factor_compression","shaft_factor_compression",
                     "base_factor_compression","shaft_factor_tension"):
            object.__setattr__(self,name,_positive_real(getattr(self,name),name))
        angle=_finite_real(self.interface_friction_angle_deg,"interface_friction_angle_deg")
        if not 0 <= angle < 90: raise ValueError("interface_friction_angle_deg must be in [0,90)")
        object.__setattr__(self,"interface_friction_angle_deg",angle)
        for name in ("shaft_limit_kpa","base_limit_kpa","nq"):
            value=getattr(self,name)
            if value is not None: object.__setattr__(self,name,_positive_real(value,name))


@dataclass(frozen=True)
class CentralBarData(SerializableModel):
    """Optional independent axial bar at the centre of a circular pile.

    The bar uses the selected longitudinal steel grade. Its physical toe may
    differ from the perimeter cage toe. Zero diameter means no central bar.
    """

    enabled: bool = False
    diameter_mm: float = 0.0
    toe_level_m: float | None = None
    search_diameters_mm: tuple[float, ...] = (16.0, 20.0, 25.0, 32.0, 40.0)
    allow_without_cage: bool = True
    bar_type: str = "rebar"
    search_types: tuple[str, ...] = ("rebar",)
    threadbar_diameters_mm: tuple[float, ...] = (25.0, 30.0, 35.0, 43.0)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.allow_without_cage, bool):
            raise TypeError("central bar switches must be booleans")
        object.__setattr__(self, "diameter_mm", _nonnegative_real(self.diameter_mm, "diameter_mm"))
        if self.toe_level_m is not None:
            object.__setattr__(self, "toe_level_m", _finite_real(self.toe_level_m, "toe_level_m"))
        raw = self.search_diameters_mm
        if not isinstance(raw, (tuple, list)) or not raw:
            raise ValueError("search_diameters_mm must contain at least one diameter")
        diameters = tuple(_positive_real(x, "search_diameters_mm") for x in raw)
        if len(set(diameters)) != len(diameters):
            raise ValueError("search_diameters_mm must be unique")
        object.__setattr__(self, "search_diameters_mm", diameters)
        central_type(self.bar_type)
        types = tuple(self.search_types)
        if not types or len(set(types)) != len(types):
            raise ValueError("search_types must be nonempty and unique")
        for kind in types:
            central_type(kind)
        object.__setattr__(self, "search_types", types)
        threadbars = tuple(_positive_real(x, "threadbar_diameters_mm")
                           for x in self.threadbar_diameters_mm)
        if not threadbars or len(set(threadbars)) != len(threadbars):
            raise ValueError("threadbar_diameters_mm must be nonempty and unique")
        if any(x not in GEWI_PLUS.diameters_mm for x in threadbars):
            raise ValueError("threadbar diameter is absent from the GEWI Plus catalogue")
        object.__setattr__(self, "threadbar_diameters_mm", threadbars)
        if self.enabled and self.diameter_mm and self.bar_type != "rebar":
            central_type(self.bar_type).area_mm2(self.diameter_mm)


@dataclass(frozen=True)
class RCDesignData(SerializableModel):
    """ULS circular RC section-design and reinforcement-optimisation inputs.

    ``reinforcement_mode`` is either ``manual`` or ``optimise``.  In optimise
    mode the selected longitudinal/shear grades and the material-library bar
    diameter lists define the discrete search space.  Candidate cages are
    rejected before section analysis if they violate the EC2/UK-NA and
    EN 1536 bored-pile detailing constraints implemented by ``rc_design``.
    """

    enabled: bool = True
    reinforcement_mode: str = "manual"
    central_bar: CentralBarData = field(default_factory=CentralBarData)
    bar_count: int = 12
    bar_diameter_mm: float = 20.0
    clear_cover_mm: float = 70.0
    bar_start_angle_deg: float = 0.0
    auto_weakest_direction: bool = True
    pile_construction_factor: float = 1.1
    ecm_mpa: float | None = None
    levels: int = 41
    resolution: int = 72
    shear_reinforcement_type: str = "helix"
    shear_steel_grade: str = "B500B"
    shear_bar_radius_mm: float = 4.0
    shear_spacing_mm: float = 125.0
    shear_helix_count: int = 1
    optimiser_longitudinal_steel_grades: tuple[str, ...] = ("B500B",)
    optimiser_shear_steel_grades: tuple[str, ...] = ("B500B",)
    # Default search pitches stay on the EN 1536-compliant side for ordinary
    # helix diameters.  Shorter pitches are exposed only by the explicit
    # non-compliant-spacing override in the UI and are still checked per
    # candidate against the actual transverse assembly diameter.
    optimiser_shear_spacings_mm: tuple[float, ...] = (
        400.0, 350.0, 300.0, 250.0, 225.0, 200.0, 175.0, 150.0, 125.0,
    )
    optimiser_allow_double_helix: bool = False
    optimiser_allow_short_transverse_spacing: bool = False
    optimiser_allow_plain_section: bool = True
    optimiser_minimum_cage_toe_level_m: float | None = None
    optimiser_use_actual_plain_capacity: bool = True
    final_high_fidelity_reanalysis: bool = True
    final_stiffness_max_iterations: int = 10
    final_stiffness_tolerance: float = 0.02

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        mode = str(self.reinforcement_mode).strip().casefold()
        if mode not in {"manual", "optimise"}:
            raise ValueError("reinforcement_mode must be 'manual' or 'optimise'")
        object.__setattr__(self, "reinforcement_mode", mode)
        if not isinstance(self.central_bar, CentralBarData):
            raise TypeError("central_bar must be CentralBarData")
        if self.bar_count == 0 and mode == "manual":
            pass  # An internal plain/centre-only section has no perimeter bars.
        else:
            object.__setattr__(self, "bar_count", _positive_int(self.bar_count, "bar_count", minimum=2))
        for name in ("bar_diameter_mm", "clear_cover_mm", "pile_construction_factor"):
            object.__setattr__(self, name, _positive_real(getattr(self, name), name))
        object.__setattr__(
            self, "bar_start_angle_deg", _finite_real(self.bar_start_angle_deg, "bar_start_angle_deg")
        )
        if not isinstance(self.auto_weakest_direction, bool):
            raise TypeError("auto_weakest_direction must be a boolean")
        if self.pile_construction_factor < 1.0:
            raise ValueError("pile_construction_factor cannot be less than 1.0")
        if self.ecm_mpa is not None:
            object.__setattr__(self, "ecm_mpa", _positive_real(self.ecm_mpa, "ecm_mpa"))
        object.__setattr__(self, "levels", _positive_int(self.levels, "levels", minimum=15))
        object.__setattr__(self, "resolution", _positive_int(self.resolution, "resolution", minimum=16))
        reinforcement_type = str(self.shear_reinforcement_type).strip().casefold()
        if reinforcement_type not in {"helix", "links"}:
            raise ValueError("shear_reinforcement_type must be 'helix' or 'links'")
        object.__setattr__(self, "shear_reinforcement_type", reinforcement_type)
        shear_steel = get_steel(self.shear_steel_grade)
        object.__setattr__(self, "shear_steel_grade", shear_steel.name)
        object.__setattr__(
            self, "shear_bar_radius_mm",
            _positive_real(self.shear_bar_radius_mm, "shear_bar_radius_mm")
        )
        object.__setattr__(
            self, "shear_spacing_mm",
            _positive_real(self.shear_spacing_mm, "shear_spacing_mm")
        )
        object.__setattr__(
            self, "shear_helix_count",
            _positive_int(self.shear_helix_count, "shear_helix_count", minimum=1),
        )
        if self.shear_helix_count not in {1, 2}:
            raise ValueError("shear_helix_count must be 1 or 2")
        if reinforcement_type != "helix" and self.shear_helix_count != 1:
            raise ValueError("shear_helix_count can only exceed 1 for helical reinforcement")

        for field_name in (
            "optimiser_longitudinal_steel_grades", "optimiser_shear_steel_grades"
        ):
            raw = getattr(self, field_name)
            if not isinstance(raw, (tuple, list)) or not raw:
                raise ValueError(f"{field_name} must contain at least one steel grade")
            grades = tuple(get_steel(str(value)).name for value in raw)
            if len(set(grades)) != len(grades):
                raise ValueError(f"{field_name} must not contain duplicate grades")
            object.__setattr__(self, field_name, grades)

        raw_spacings = self.optimiser_shear_spacings_mm
        if not isinstance(raw_spacings, (tuple, list)) or not raw_spacings:
            raise ValueError("optimiser_shear_spacings_mm must contain at least one spacing")
        spacings = tuple(
            _positive_real(value, f"optimiser_shear_spacings_mm[{index}]")
            for index, value in enumerate(raw_spacings)
        )
        if len(set(spacings)) != len(spacings):
            raise ValueError("optimiser_shear_spacings_mm must not contain duplicate spacings")
        object.__setattr__(self, "optimiser_shear_spacings_mm", spacings)
        if not isinstance(self.optimiser_allow_double_helix, bool):
            raise TypeError("optimiser_allow_double_helix must be a boolean")
        if not isinstance(self.optimiser_allow_short_transverse_spacing, bool):
            raise TypeError("optimiser_allow_short_transverse_spacing must be a boolean")
        if not isinstance(self.optimiser_allow_plain_section, bool):
            raise TypeError("optimiser_allow_plain_section must be a boolean")
        if self.optimiser_minimum_cage_toe_level_m is not None:
            object.__setattr__(
                self, "optimiser_minimum_cage_toe_level_m",
                _finite_real(self.optimiser_minimum_cage_toe_level_m, "optimiser_minimum_cage_toe_level_m")
            )
        if not isinstance(self.optimiser_use_actual_plain_capacity, bool):
            raise TypeError("optimiser_use_actual_plain_capacity must be a boolean")
        if not isinstance(self.final_high_fidelity_reanalysis, bool):
            raise TypeError("final_high_fidelity_reanalysis must be a boolean")
        object.__setattr__(self, "final_stiffness_max_iterations", _positive_int(self.final_stiffness_max_iterations, "final_stiffness_max_iterations"))
        object.__setattr__(self, "final_stiffness_tolerance", _positive_real(self.final_stiffness_tolerance, "final_stiffness_tolerance"))


@dataclass(frozen=True)
class RestraintData(SerializableModel):
    """A point spring restraint and its optional absolute movement limits."""

    level_m: float = 0.0
    lateral_stiffness_kn_per_m: float = 100_000.0
    rotational_stiffness_kn_m_per_rad: float = 0.0
    max_lateral_displacement_m: float | None = None
    max_rotation_rad: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "level_m", _finite_real(self.level_m, "level_m"))
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        object.__setattr__(self, "name", self.name.strip())
        for field_name in (
            "lateral_stiffness_kn_per_m",
            "rotational_stiffness_kn_m_per_rad",
        ):
            object.__setattr__(
                self, field_name, _nonnegative_real(getattr(self, field_name), field_name)
            )
        if (
            self.lateral_stiffness_kn_per_m == 0.0
            and self.rotational_stiffness_kn_m_per_rad == 0.0
        ):
            raise ValueError("a restraint must have positive lateral or rotational stiffness")
        for field_name in ("max_lateral_displacement_m", "max_rotation_rad"):
            value = getattr(self, field_name)
            normalized = None if value is None else _nonnegative_real(value, field_name)
            object.__setattr__(self, field_name, normalized)


@dataclass(frozen=True)
class AllowableMaxima(SerializableModel):
    """Optional absolute reporting limits; these are not design capacities."""

    max_soil_pressure_kpa: float | None = None
    max_soil_force_kn: float | None = None
    max_lateral_displacement_m: float | None = None
    max_rotation_rad: float | None = None
    max_shear_force_kn: float | None = None
    max_bending_moment_kn_m: float | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            normalized = None if value is None else _nonnegative_real(value, item.name)
            object.__setattr__(self, item.name, normalized)


def _default_soil_profile() -> SoilProfile:
    return SoilProfile(
        surcharge_kpa=0.0,
        layers=(
            SoilLayer(
                name="London Clay",
                top_level_m=0.0,
                bottom_level_m=-500.0,
                undrained_shear_strength_at_top_kpa=59.0,
                undrained_shear_strength_gradient_kpa_per_m=7.95,
                lateral_modulus_mpa=59.0,
                friction_angle_deg=0.0,
                unit_weight_kn_m3=20.0,
            ),
        ),
    )


@dataclass(frozen=True)
class AnalysisInput(SerializableModel):
    """Complete, self-validating input case for a lateral pile analysis."""

    general: GeneralData = field(default_factory=GeneralData)
    soil: SoilProfile = field(default_factory=_default_soil_profile)
    materials: MaterialSelection = field(default_factory=MaterialSelection)
    pile: PileData = field(default_factory=PileData)
    groundwater: GroundwaterData = field(default_factory=GroundwaterData)
    loads: tuple[LoadData, ...] = field(default_factory=lambda: (LoadData(),))
    restraints: tuple[RestraintData, ...] = ()
    allowable_maxima: AllowableMaxima = field(default_factory=AllowableMaxima)
    vertical_loads: VerticalLoadData = field(default_factory=VerticalLoadData)
    axial_design: AxialDesignData = field(default_factory=AxialDesignData)
    axial_depth_optimisation: AxialDepthOptimisationData = field(default_factory=AxialDepthOptimisationData)
    rc_design: RCDesignData = field(default_factory=RCDesignData)

    def __post_init__(self) -> None:
        for field_name, expected_type in (
            ("general", GeneralData),
            ("soil", SoilProfile),
            ("materials", MaterialSelection),
            ("pile", PileData),
            ("groundwater", GroundwaterData),
            ("allowable_maxima", AllowableMaxima),
            ("vertical_loads", VerticalLoadData),
            ("axial_design", AxialDesignData),
            ("axial_depth_optimisation", AxialDepthOptimisationData),
            ("rc_design", RCDesignData),
        ):
            if not isinstance(getattr(self, field_name), expected_type):
                raise TypeError(f"{field_name} must be {expected_type.__name__}")

        for field_name, expected_type in (
            ("loads", LoadData),
            ("restraints", RestraintData),
        ):
            raw_values = getattr(self, field_name)
            if not isinstance(raw_values, (tuple, list)):
                raise TypeError(f"{field_name} must be a sequence")
            normalized = tuple(raw_values)
            if not all(isinstance(value, expected_type) for value in normalized):
                raise TypeError(f"every item in {field_name} must be {expected_type.__name__}")
            object.__setattr__(self, field_name, normalized)

        required_nodes = (
            math.ceil(self.pile.length_m / self.general.max_node_spacing_m - 1.0e-12) + 1
        )
        if required_nodes > self.general.max_nodes:
            raise ValueError(
                f"max_nodes={self.general.max_nodes} cannot discretize the "
                f"{self.pile.length_m:g} m pile at max_node_spacing_m="
                f"{self.general.max_node_spacing_m:g}; at least {required_nodes} "
                "nodes are required"
            )

        if not (
            self.soil.bottom_level_m - _LEVEL_TOLERANCE_M
            <= self.pile.toe_level_m
            <= self.soil.top_level_m + _LEVEL_TOLERANCE_M
        ):
            raise ValueError("pile toe must lie within the supplied soil profile")

        for collection_name in ("loads", "restraints"):
            for index, item in enumerate(getattr(self, collection_name)):
                if not (
                    self.pile.toe_level_m - _LEVEL_TOLERANCE_M
                    <= item.level_m
                    <= self.pile.head_level_m + _LEVEL_TOLERANCE_M
                ):
                    raise ValueError(
                        f"{collection_name}[{index}].level_m={item.level_m:g} lies "
                        "outside the pile head-to-toe interval"
                    )
        center = self.rc_design.central_bar
        if center.enabled and center.toe_level_m is not None and not (
            self.pile.toe_level_m - _LEVEL_TOLERANCE_M <= center.toe_level_m
            <= self.pile.head_level_m + _LEVEL_TOLERANCE_M
        ):
            raise ValueError("central bar toe must lie between pile toe and pile head")

    @property
    def minimum_node_count(self) -> int:
        return math.ceil(self.pile.length_m / self.general.max_node_spacing_m - 1.0e-12) + 1

    @property
    def pile_flexural_rigidity_kn_m2(self) -> float:
        # 1 MPa = 1000 kN/m2; multiplying by I [m4] gives EI [kN m2].
        return (
            self.materials.concrete.elastic_modulus_mpa
            * 1_000.0
            * self.pile.second_moment_of_area_m4
        )

    @property
    def number_of_loads(self) -> int:
        return len(self.loads)

    @property
    def number_of_restraints(self) -> int:
        return len(self.restraints)

    @property
    def soil_profile(self) -> SoilProfile:
        """Descriptive alias retained for callers that prefer the full name."""

        return self.soil

    @property
    def material_selection(self) -> MaterialSelection:
        return self.materials


def load_case(path: str | Path) -> AnalysisInput:
    return AnalysisInput.from_json_file(path)


def save_case(case: AnalysisInput, path: str | Path, *, indent: int | None = 2) -> None:
    if not isinstance(case, AnalysisInput):
        raise TypeError("case must be an AnalysisInput")
    case.to_json_file(path, indent=indent)


# Concise aliases make the public vocabulary natural without changing the
# canonical JSON schema above.
AnalysisCase = AnalysisInput
AppliedLoad = LoadData
Restraint = RestraintData
SoilStratum = SoilLayer


__all__ = [
    "AllowableMaxima",
    "AnalysisCase",
    "AnalysisInput",
    "AppliedLoad",
    "GeneralData",
    "GroundwaterData",
    "LoadData",
    "VerticalLoadData",
    "MaterialSelection",
    "PileData",
    "RCDesignData",
    "Restraint",
    "RestraintData",
    "SerializableModel",
    "SoilLayer",
    "SoilProfile",
    "SoilStratum",
    "load_case",
    "save_case",
]
