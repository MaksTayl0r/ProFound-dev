"""ALP-compatible soil data and ultimate axial compression capacity for circular piles."""
from __future__ import annotations

import math
from functools import lru_cache
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    if __package__:
        from .sections import GoverningSection
    else:
        from sections import GoverningSection

_LEVEL_TOLERANCE_M = 1.0e-9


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


def _required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    return stripped


def _earth_pressure_beta(k: float | None, delta_deg: float | None) -> float | None:
    """ALP earth-pressure shaft coefficient, with delta in degrees."""
    if k is None and delta_deg is None:
        return None
    if k is None or delta_deg is None:
        raise ValueError("Supply earth_pressure_k and interface_friction_angle_deg together")
    k = _positive_real(k, "earth_pressure_k")
    delta = _finite_real(delta_deg, "interface_friction_angle_deg")
    if not 0 <= delta < 90:
        raise ValueError("interface_friction_angle_deg must be in [0, 90)")
    return k * math.tan(math.radians(delta))


@dataclass(frozen=True)
class SoilLayer:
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
    effective_friction_angle_deg: float | None = None
    earth_pressure_k: float | None = None
    interface_friction_angle_deg: float | None = None
    effective_cohesion_kpa: float = 0.0
    drained_lateral_modulus_mpa: float | None = None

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
        if self.effective_friction_angle_deg is not None:
            phi = _finite_real(self.effective_friction_angle_deg, "effective_friction_angle_deg")
            if not 0 <= phi <= 60:
                raise ValueError("effective_friction_angle_deg must be in [0, 60]")
        _nonnegative_real(self.effective_cohesion_kpa, "effective_cohesion_kpa")
        if self.drained_lateral_modulus_mpa is not None:
            _positive_real(self.drained_lateral_modulus_mpa, "drained_lateral_modulus_mpa")
        _earth_pressure_beta(self.earth_pressure_k, self.interface_friction_angle_deg)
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
class SoilProfile:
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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SoilProfile:
        """Read the soil object of an ALP JSON case."""
        return cls(**{**data, "layers": tuple(SoilLayer(**row) for row in data["layers"])})


@dataclass(frozen=True)
class GroundwaterData:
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


def _nq(phi_deg: float) -> float:
    """Classical surcharge bearing factor; explicit and monotonic in phi."""
    phi = math.radians(max(0.0, min(60.0, phi_deg)))
    if abs(phi) < 1e-12:
        return 1.0
    return math.exp(math.pi * math.tan(phi)) * math.tan(math.pi / 4 + phi / 2) ** 2


def _effective_stress(soil: SoilProfile, water: GroundwaterData, level: float) -> float:
    total = soil.surcharge_kpa
    for layer in soil.layers:
        thickness = min(max(layer.top_level_m - level, 0.0), layer.thickness_m)
        total += layer.unit_weight_kn_m3 * thickness
    return max(0.0, total - water.pressure_kpa(level))


@dataclass(frozen=True)
class AxialCapacity:
    shaft_kn: float
    base_kn: float
    design_kn: float

    @property
    def total_kn(self) -> float:
        return self.shaft_kn + self.base_kn


@dataclass(frozen=True)
class CapacityComparison:
    alpha: AxialCapacity
    beta: AxialCapacity
    selected_method: str
    design_self_weight_kn: float

    @property
    def undrained_head_kn(self) -> float:
        return self.alpha.design_kn - self.design_self_weight_kn

    @property
    def drained_head_kn(self) -> float:
        return self.beta.design_kn - self.design_self_weight_kn

    @property
    def capacity(self) -> float:
        """Governing net design head resistance in kN, including pile weight."""
        return min(self.undrained_head_kn, self.drained_head_kn)

    # Existing callers read the original undrained ultimate results here.
    @property
    def shaft_kn(self) -> float:
        return self.alpha.shaft_kn

    @property
    def base_kn(self) -> float:
        return self.alpha.base_kn

    @property
    def total_kn(self) -> float:
        return self.alpha.total_kn


# Eight-point Gauss-Legendre rule, as used by ALP's axial_capacity_summary.
_GAUSS_RULE = (
    (-0.9602898564975363, 0.1012285362903763),
    (-0.7966664774136267, 0.2223810344533745),
    (-0.5255324099163290, 0.3137066458778873),
    (-0.1834346424956498, 0.3626837833783620),
    ( 0.1834346424956498, 0.3626837833783620),
    ( 0.5255324099163290, 0.3137066458778873),
    ( 0.7966664774136267, 0.2223810344533745),
    ( 0.9602898564975363, 0.1012285362903763),
)


def _layer_beta(layer: SoilLayer, beta: float | None, default_beta: float | None) -> float | None:
    if beta is not None:
        return beta
    local = _earth_pressure_beta(layer.earth_pressure_k, layer.interface_friction_angle_deg)
    return default_beta if local is None else local


def axial_capacity(
    diameter_m: float,
    length_m: float,
    soil: SoilProfile | Mapping[str, Any],
    *,
    head_level_m: float | None = None,
    alpha: float = 0.5,
    nc: float = 9.0,
    shaft_limit_kpa: float | None = None,
    base_limit_kpa: float | None = None,
    beta: float | None = None,
    earth_pressure_k: float | None = None,
    interface_friction_angle_deg: float | None = None,
    nq: float | None = None,
    groundwater: GroundwaterData | Mapping[str, Any] = GroundwaterData(),
    pile_type: str = "cfa",
    resistance_set: str = "R4",
    sls_verified: bool = False,
    model_factor: float = 1.4,
    concrete_unit_weight_kn_m3: float = 25.0,
    self_weight_factor: float = 1.35,
    eligible_methods: tuple[str, ...] = ("alpha", "beta"),
) -> CapacityComparison:
    """Compare alpha/Nc and beta/Nq compression resistances in kN.

    Length runs down from the head (default ground level). Water defaults to
    0 mOD. For drained bearing, effective_friction_angle_deg overrides the
    ALP friction_angle_deg at the toe. For drained shaft resistance supply
    earth_pressure_k and interface_friction_angle_deg per layer or as defaults
    for the pile. A specified beta overrides all layer coefficients. Legacy
    profiles without drained inputs retain beta=0.25 with a warning.

    Each method reports ultimate components and an ALP UK EC7 design
    resistance before weight. Both checks must pass. The available head
    capacity deducts the factored gross pile weight from the lower resistance.
    """
    if isinstance(soil, Mapping):
        soil = SoilProfile.from_dict(soil)
    diameter = _positive_real(diameter_m, "diameter_m")
    length = _positive_real(length_m, "length_m")
    head = soil.top_level_m if head_level_m is None else _finite_real(head_level_m, "head_level_m")
    toe = head - length
    toe_layer = soil.layer_at_level(toe)
    alpha = _positive_real(alpha, "alpha")
    nc = _positive_real(nc, "nc")
    shaft_cap = math.inf if shaft_limit_kpa is None else _positive_real(shaft_limit_kpa, "shaft_limit_kpa")
    base_cap = math.inf if base_limit_kpa is None else _positive_real(base_limit_kpa, "base_limit_kpa")

    default_beta = _earth_pressure_beta(earth_pressure_k, interface_friction_angle_deg)
    if beta is not None:
        beta = _positive_real(beta, "beta")
        if default_beta is not None:
            raise ValueError("Specify either beta or the pile-wide K and interface angle")
    phi = toe_layer.effective_friction_angle_deg
    if phi is None:
        phi = toe_layer.friction_angle_deg
        if nq is None and phi == 0 and "beta" in eligible_methods:
            warnings.warn(
                f"{toe_layer.name}: ALP friction_angle_deg is zero, giving Nq=1. "
                "Supply effective_friction_angle_deg for drained bearing or specify nq.",
                stacklevel=2,
            )
    nq = _nq(phi) if nq is None else _positive_real(nq, "nq")
    if isinstance(groundwater, Mapping):
        groundwater = GroundwaterData(**groundwater)
    if not isinstance(groundwater, GroundwaterData):
        raise TypeError("groundwater must be GroundwaterData or an ALP groundwater mapping")
    if set(eligible_methods) != {"alpha", "beta"}:
        raise ValueError("Both alpha and beta are required")
    unit_weight = _positive_real(concrete_unit_weight_kn_m3, "concrete_unit_weight_kn_m3")
    weight_factor = _positive_real(self_weight_factor, "self_weight_factor")
    if pile_type not in ("cfa", "bored", "driven") or resistance_set not in ("R1", "R4"):
        raise ValueError("Use cfa, bored or driven with R1 or R4")
    if not isinstance(sls_verified, bool):
        raise TypeError("sls_verified must be a boolean")
    model_factor = _positive_real(model_factor, "model_factor")

    # Compression factors from ALP _uk_factors, applied separately to shaft and base.
    if resistance_set == "R1":
        gs, gb = 1.0, 1.0
    elif pile_type == "driven":
        gs, gb = (1.3, 1.5) if sls_verified else (1.5, 1.7)
    else:
        gs, gb = (1.4, 1.7) if sls_verified else (1.6, 2.0)

    legacy_layers = []
    alpha_shaft = beta_shaft = 0.0
    for layer in soil.layers:
        upper = min(head, soil.top_level_m, layer.top_level_m)
        lower = max(toe, layer.bottom_level_m)
        if upper <= lower + 1e-12:
            continue
        layer_beta = _layer_beta(layer, beta, default_beta)
        if layer_beta is None:
            legacy_layers.append(layer.name)
            layer_beta = 0.25
        mid = (upper + lower) / 2
        half = (upper - lower) / 2
        alpha_integral = beta_integral = 0.0
        for point, weight in _GAUSS_RULE:
            level = mid + half * point
            cu = layer.undrained_shear_strength_kpa(level)
            effective = _effective_stress(soil, groundwater, level)
            alpha_integral += weight * max(0.0, min(alpha * cu, shaft_cap))
            beta_integral += weight * min(layer_beta * effective, shaft_cap)
        alpha_shaft += math.pi * diameter * half * alpha_integral
        beta_shaft += math.pi * diameter * half * beta_integral

    if legacy_layers and "beta" in eligible_methods:
        warnings.warn(
            f"Using legacy beta=0.25 for {', '.join(legacy_layers)}. "
            "Supply earth_pressure_k and interface_friction_angle_deg to derive beta.",
            stacklevel=2,
        )

    def result(shaft: float, pressure: float) -> AxialCapacity:
        base = max(0.0, min(pressure, base_cap)) * math.pi * diameter**2 / 4
        return AxialCapacity(shaft, base, (shaft / gs + base / gb) / model_factor)

    # ALP applies the two-diameter cutoff only to Nc bearing.
    nc_pressure = 0.0
    if soil.top_level_m - toe >= 2 * diameter:
        nc_pressure = nc * toe_layer.undrained_shear_strength_kpa(toe)
    alpha_result = result(alpha_shaft, nc_pressure)
    beta_result = result(beta_shaft, nq * _effective_stress(soil, groundwater, toe))
    checks = {"alpha": alpha_result, "beta": beta_result}
    selected = min(checks, key=lambda method: checks[method].design_kn)
    weight = math.pi * diameter**2 * length / 4 * unit_weight * weight_factor
    return CapacityComparison(alpha_result, beta_result, selected, weight)


@dataclass(frozen=True)
class LateralLimit:
    """ALP plastic soil limits, before any additional resistance factors.

    free_kn is the maximum head shear at zero head couple. shear_bound_kn
    allows an arbitrary balancing couple. Neither is a movement limit.
    """
    free_kn: float
    shear_bound_kn: float
    moment_bound_knm: float
    pivots: tuple[tuple[float, float], ...]

    def permits(self, hx, hy, mx=0., my=0.):
        """Necessary equilibrium bounds for simultaneous biaxial head actions.
        Exact for coplanar actions. The nonlinear solver checks compatibility.
        Positive z downward, so sum(z*Fx)=My and sum(z*Fy)=-Mx.
        """
        return (math.hypot(hx,hy) <= self.shear_bound_kn + 1e-7
                and math.hypot(mx,my) <= self.moment_bound_knm + 1e-7
                and all(math.hypot(z*hx-my,z*hy+mx) <= bound + 1e-7
                        for z,bound in self.pivots))


def _lateral_limit(depths, limits):
    # Virtual rigid rotation about each node. For M=0 the dual minimum
    # of sum(P_i*abs(1-lambda*z_i)) occurs at a breakpoint or lambda=0.
    import numpy as np
    z = np.asarray(depths)
    p = np.asarray(limits)
    total = float(p.sum())
    moments = float(p @ z)
    force_prefix = np.cumsum(p)
    moment_prefix = np.cumsum(p*z)
    bounds = z*(2*force_prefix-total) + moments-2*moment_prefix
    pivots = tuple((float(t),max(0.,float(b))) for t,b in zip(z,bounds) if t>0.)
    return LateralLimit(min([total]+[b/t for t,b in pivots]),total,moments,pivots)


@lru_cache(maxsize=2048)
def _scheduled_row(diameter, depth, head, soil, options, profiles, water, general):
    if __package__:
        from ._alp import mesh, models
        from ._alp.soil import scheduled_springs
        from ._alp.axial import scheduled_axial
    else:
        from _alp import mesh, models
        from _alp.soil import scheduled_springs
        from _alp.axial import scheduled_axial
    result = axial_capacity(diameter, depth, soil, head_level_m=head, **dict(options))
    pile = models.PileData(head_level_m=head,toe_level_m=head-depth,diameter_m=diameter)
    limits = []
    for profile, design in profiles:
        grid = mesh.generate_pile_mesh(pile, profile, water,
            max_spacing_m=general.max_node_spacing_m, max_nodes=general.max_nodes)
        scheduled_axial(tuple(grid.levels_m), pile, profile, water, design)
        springs = scheduled_springs(tuple(grid.levels_m), pile, profile, water,
                                    general.soil_stiffness_factor)
        limits.append(_lateral_limit(grid.depths_m, springs.plastic_limit_kn))
    return result, *limits


@dataclass(frozen=True)
class ScheduleRow:
    diameter_m: float
    depth_m: float
    toe_level_m: float
    result: CapacityComparison
    passes: tuple[bool, ...]
    undrained_lateral: LateralLimit
    drained_lateral: LateralLimit

    @property
    def lateral_capacity_kn(self):
        """Governing free-head lateral limit at zero applied moment."""
        return min(self.undrained_lateral.free_kn, self.drained_lateral.free_kn)

    @property
    def lateral_bound_kn(self):
        return min(self.undrained_lateral.shear_bound_kn, self.drained_lateral.shear_bound_kn)

    def permits_lateral(self, hx, hy, mx=0., my=0.):
        return all(lim.permits(hx,hy,mx,my) for lim in
                   (self.undrained_lateral,self.drained_lateral))

    @property
    def volume_m3(self) -> float:
        """Gross cylindrical pile volume from head to toe, in cubic metres."""
        return math.pi * self.diameter_m**2 * self.depth_m / 4


@dataclass(frozen=True)
class CapacitySchedule:
    """Rows are grouped by diameter. Pass flags follow the input load order."""

    loads_kn: tuple[float, ...]
    rows: tuple[ScheduleRow, ...]

    def __str__(self) -> str:
        headings = ["D (m)", "Depth (m)", "Toe (mOD)", "Weight Ed (kN)", "Alpha net (kN)", "Beta net (kN)",
                    "Method", "Capacity (kN)", "H free U (kN)", "H free D (kN)",
                    "H free min (kN)", "H bound (kN)"]
        headings.extend(f"{load:g} kN" for load in self.loads_kn)
        table = [headings]
        for row in self.rows:
            result = row.result
            cells = [
                f"{row.diameter_m:g}", f"{row.depth_m:.2f}", f"{row.toe_level_m:.3f}",
                f"{result.design_self_weight_kn:.2f}", f"{result.undrained_head_kn:.2f}",
                f"{result.drained_head_kn:.2f}",
                result.selected_method, f"{result.capacity:.2f}",
                f"{row.undrained_lateral.free_kn:.2f}", f"{row.drained_lateral.free_kn:.2f}",
                f"{row.lateral_capacity_kn:.2f}", f"{row.lateral_bound_kn:.2f}",
            ]
            cells.extend("PASS" if passed else "FAIL" for passed in row.passes)
            table.append(cells)
        widths = [max(map(len, column)) for column in zip(*table)]
        return "\n".join(
            "  ".join(cell.rjust(width) for cell, width in zip(line, widths))
            for line in table
        )


def capacity_schedule(
    max_depths_m: Mapping[float, float],
    loads_kn: Iterable[float],
    soil: SoilProfile | Mapping[str, Any],
    *,
    head_level_m: float | None = None,
    soil_stiffness_factor: float = 0.8,
    **capacity_options: Any,
) -> CapacitySchedule:
    """Tabulate axial design resistance and ALP lateral plastic limits at quarter-metre depths below the pile head.

    Map each diameter in metres to its maximum bored depth in metres. Supply
    design compression loads in kN. Each row compares the unrounded selected
    resistance against every load. Additional options go to axial_capacity.

    Example: print(capacity_schedule({0.45: 18, 0.6: 25}, [500, 900], soil))
    """
    if not isinstance(max_depths_m, Mapping) or not max_depths_m:
        raise ValueError("Supply at least one diameter and maximum bored depth")
    loads = tuple(_nonnegative_real(load, "design compression load") for load in loads_kn)
    if not loads:
        raise ValueError("Supply at least one design compression load")
    if isinstance(soil, Mapping):
        soil = SoilProfile.from_dict(soil)
    head = soil.top_level_m if head_level_m is None else _finite_real(head_level_m, "head_level_m")
    groundwater = capacity_options.get("groundwater", GroundwaterData())
    if isinstance(groundwater, Mapping):
        groundwater = GroundwaterData(**groundwater)
    capacity_options["groundwater"] = groundwater
    if "eligible_methods" in capacity_options:
        capacity_options["eligible_methods"] = tuple(capacity_options["eligible_methods"])
    general, _, water, states = _alp_profiles(soil, groundwater, "C30/37",
                                              soil_stiffness_factor, capacity_options)
    profiles = tuple((profile,design) for _,profile,design in states)
    options = tuple(sorted(capacity_options.items()))
    profile_depth = head - soil.bottom_level_m
    first_step = max(1, math.ceil((head - soil.top_level_m - _LEVEL_TOLERANCE_M) * 4))
    rows = []
    for diameter_m, max_depth_m in max_depths_m.items():
        diameter = _positive_real(diameter_m, "diameter_m")
        limit = _positive_real(max_depth_m, "max_depth_m")
        last_step = math.floor(limit * 4)
        if last_step / 4 > profile_depth + _LEVEL_TOLERANCE_M:
            last_step = math.floor((profile_depth + _LEVEL_TOLERANCE_M) * 4)
            warnings.warn(
                f"Diameter {diameter:g} m: soil data ends at {profile_depth:g} m "
                f"below the head. Schedule limited to {last_step / 4:g} m.",
                stacklevel=2,
            )
        if last_step < first_step:
            raise ValueError(f"No 0.25 m depth within the soil and boring limits for {diameter:g} m")
        for step in range(first_step, last_step + 1):
            depth = step / 4
            result, undrained, drained = _scheduled_row(
                diameter, depth, head, soil, options, profiles, water, general)
            passes = tuple(load <= result.capacity for load in loads)
            rows.append(ScheduleRow(diameter, depth, head - depth, result, passes, undrained, drained))
    return CapacitySchedule(loads, tuple(rows))


def minimum_volume_candidate(schedule: CapacitySchedule, load_kn: float) -> ScheduleRow | None:
    """Return the axial-only minimum. Use optimise_pile for coupled checks.

    The load may differ from the schedule's original loads. Equal volumes
    favour the shallower pile. The returned pass flags refer to the original loads.
    """
    load = _nonnegative_real(load_kn, "design compression load")
    feasible = (row for row in schedule.rows if row.result.capacity >= load)
    return min(feasible, key=lambda row: (row.volume_m3, row.depth_m), default=None)


def elastic_settlement_mm(
    diameter_m: float,
    length_m: float,
    head_load_kn: float,
    *,
    pile_modulus_mpa: float,
    g_tip_mpa: float,
    poisson: float,
    g_mean_mpa: float | None = None,
    g_base_mpa: float | None = None,
    eta: float = 1.0,
    influence_radius_m: float | None = None,
) -> float:
    """Randolph-Wroth compressible pile, HKIE Foundations Handbook HV-1.

    Fully embedded shaft, applied head load only. G_tip is shaft soil G at
    toe level. Mean shaft G and G below the base default to G_tip. For a
    linear profile the mean is the mid-depth value. eta = base/shaft diameter.
    """
    diameter = _positive_real(diameter_m, "diameter_m")
    length = _positive_real(length_m, "length_m")
    load = _nonnegative_real(head_load_kn, "head_load_kn")
    ep = _positive_real(pile_modulus_mpa, "pile_modulus_mpa")
    gl = _positive_real(g_tip_mpa, "g_tip_mpa")
    gm = gl if g_mean_mpa is None else _positive_real(g_mean_mpa, "g_mean_mpa")
    gb = gl if g_base_mpa is None else _positive_real(g_base_mpa, "g_base_mpa")
    nu = _finite_real(poisson, "poisson")
    if not -1 < nu <= 0.5:
        raise ValueError("Soil Poisson ratio must be in (-1, 0.5]")
    eta = _positive_real(eta, "eta")
    rho, xi, stiffness_ratio = gm / gl, gl / gb, ep / gl
    radius = (0.25 + (2.5 * rho * (1 - nu) - 0.25) * xi) * length
    if influence_radius_m is not None:
        radius = _positive_real(influence_radius_m, "influence_radius_m")
    if radius <= diameter / 2:
        raise ValueError("Elastic influence radius must exceed the shaft radius")
    zeta = math.log(2 * radius / diameter)
    mu_l = 2 * math.sqrt(2 / (zeta * stiffness_ratio)) * length / diameter
    transfer = math.tanh(mu_l) / mu_l * length / diameter
    base = 2 * eta / ((1 - nu) * xi)
    numerator = base + 2 * math.pi * rho * transfer / zeta
    denominator = 1 + 4 * base * transfer / (math.pi * stiffness_ratio)
    # MPa to kPa and metres to mm cancel.
    return load * denominator / (diameter * gl * numerator)


@dataclass(frozen=True)
class AxialSettlement:
    """ALP movement including distributed weight, positive down from unloaded state."""

    head_load_kn: float
    diameter_m: float
    pile_modulus_mpa: float
    depths_m: tuple[float, ...]
    movements_mm: tuple[float, ...]
    forces_kn: tuple[float, ...]

    @property
    def head_mm(self) -> float:
        return self.movements_mm[0]

    @property
    def toe_mm(self) -> float:
        return self.movements_mm[-1]

    @property
    def shortening_mm(self) -> float:
        return self.head_mm - self.toe_mm


def _settlement(case, depths, displacement, forces):
    return AxialSettlement(
        case.vertical_loads.axial_force_kn, case.pile.diameter_m,
        case.materials.concrete.elastic_modulus_mpa, tuple(map(float, depths)),
        tuple(map(float, displacement * 1000)), tuple(map(float, forces)),
    )


@dataclass(frozen=True)
class LoadCase:
    """Simultaneous design actions at the free head, excluding pile weight."""

    axial_force_kn: float
    lateral_force_kn: float
    moment_kn_m: float
    name: str = "Head load"
    service_axial_kn: float | None = None

    def __post_init__(self) -> None:
        if self.service_axial_kn is not None:
            _nonnegative_real(self.service_axial_kn, "service_axial_kn")
        _nonnegative_real(self.axial_force_kn, "axial_force_kn")
        _finite_real(self.lateral_force_kn, "lateral_force_kn")
        _finite_real(self.moment_kn_m, "moment_kn_m")
        _required_text(self.name, "name")


@dataclass(frozen=True)
class EquilibriumCheck:
    load: LoadCase
    condition: str
    status: str
    detail: str = ""
    structural: GoverningSection | None = None
    failures: tuple[GoverningSection, ...] = ()
    section_points: tuple[GoverningSection, ...] = ()
    design_settlement: AxialSettlement | None = None
    service_settlement: AxialSettlement | None = None
    service_error: str = ""


@dataclass(frozen=True)
class CandidateTrial:
    row: ScheduleRow
    checks: tuple[EquilibriumCheck, ...]


@dataclass(frozen=True)
class PileSearch:
    candidate: ScheduleRow | None
    trials: tuple[CandidateTrial, ...]
    schedule: CapacitySchedule

    @property
    def settlement_checks(self) -> tuple[EquilibriumCheck, ...]:
        """Selected pile checks in load order, undrained then drained."""
        return self.trials[-1].checks if self.candidate is not None else ()

    @property
    def reinforcement_depths_m(self) -> tuple[float, ...] | None:
        """Failed mesh depths below the head. None means no structural assessment."""
        if self.candidate is None or not self.trials[-1].checks[0].structural:
            return None
        return tuple(sorted({
            point.depth_m
            for case in self.trials[-1].checks
            for point in case.failures
        }))

    @property
    def unresolved(self) -> tuple[CandidateTrial, ...]:
        """Smaller candidates where numerical failure prevented a decision."""
        return tuple(
            trial for trial in self.trials
            if any(check.status == "nonconvergence" for check in trial.checks)
        )


def optimise_pile(max_depths_m, loads, soil, **options) -> PileSearch:
    """Return the first geotechnically feasible pile, or the exhausted search."""
    return next(iter_piles(max_depths_m, loads, soil, **options))


def _alp_profiles(soil, groundwater, concrete_grade, soil_stiffness_factor, capacity_options):
    """Shared ALP inputs for force and displacement controlled analyses."""
    if __package__:
        from ._alp import models
    else:
        from _alp import models
    default_beta = _earth_pressure_beta(
        capacity_options.get("earth_pressure_k"),
        capacity_options.get("interface_friction_angle_deg"),
    )

    def make_layer(layer: SoilLayer, drained: bool) -> models.SoilLayer:
        phi = layer.effective_friction_angle_deg
        if phi is None:
            phi = layer.friction_angle_deg
        coefficient = _layer_beta(layer, capacity_options.get("beta"), default_beta)
        return models.SoilLayer(
            name=layer.name, top_level_m=layer.top_level_m, bottom_level_m=layer.bottom_level_m,
            unit_weight_kn_m3=layer.unit_weight_kn_m3,
            friction_angle_deg=phi if drained else 0.0,
            undrained_shear_strength_at_top_kpa=(
                layer.effective_cohesion_kpa if drained else layer.undrained_shear_strength_at_top_kpa
            ),
            undrained_shear_strength_gradient_kpa_per_m=(
                0.0 if drained else layer.undrained_shear_strength_gradient_kpa_per_m
            ),
            lateral_modulus_mpa=(
                layer.drained_lateral_modulus_mpa or layer.lateral_modulus_mpa
                if drained else layer.lateral_modulus_mpa
            ),
            shaft_beta=coefficient,
        )

    general = models.GeneralData(soil_stiffness_factor=soil_stiffness_factor, head_restraint=False)
    materials = models.MaterialSelection(concrete_grade=concrete_grade)
    water = models.GroundwaterData(**vars(groundwater))
    shared = {key: capacity_options[key] for key in (
        "alpha", "nc", "nq", "shaft_limit_kpa", "base_limit_kpa", "pile_type",
        "resistance_set", "sls_verified", "model_factor",
    ) if key in capacity_options}
    profiles = []
    for condition, shaft, base in (("undrained", "alpha", "nc"), ("drained", "beta", "nq")):
        profile = models.SoilProfile(
            tuple(make_layer(layer, condition == "drained") for layer in soil.layers),
            soil.surcharge_kpa,
        )
        design = models.AxialDesignData(shaft_method=shaft, base_method=base, **shared)
        profiles.append((condition, profile, design))

    return general, materials, water, profiles


def iter_piles(
    max_depths_m: Mapping[float, float],
    loads: Iterable[LoadCase | Mapping[str, Any]],
    soil: SoilProfile | Mapping[str, Any],
    *,
    groundwater: GroundwaterData | Mapping[str, Any] = GroundwaterData(),
    concrete_grade: str = "C30/37",
    check_plain_concrete: bool = True,
    pile_construction_factor: float = 1.1,
    concrete_unit_weight_kn_m3: float = 25.0,
    self_weight_factor: float = 1.35,
    soil_stiffness_factor: float = 0.8,
    head_level_m: float | None = None,
    stop_before=None,
    required_depth_m: float | None = None,
    _prepared_schedule=None,
    **capacity_options: Any,
) -> Iterable[PileSearch]:
    """Yield each geotechnical pass in volume order, then a final empty result.
    The optional stop predicate is evaluated before solving a new row.

    Each case uses the original head actions. ALP distributes the pile weight
    and checks both N*y directions. Stop a trial on the first failed check.
    After geotechnical selection, report plain-concrete failures at each mesh
    depth. They do not affect selection. Set check_plain_concrete=False to skip
    this assessment. Inspect unresolved before claiming a proven minimum.
    """
    if __package__:
        from ._alp import analysis, models
        from ._alp.axial import AxialCapacityError, AxialConvergenceError
    else:
        from _alp import analysis, models
        from _alp.axial import AxialCapacityError, AxialConvergenceError
    from numpy.linalg import LinAlgError

    cases = tuple(LoadCase(**item) if isinstance(item, Mapping) else item for item in loads)
    if not cases or not all(isinstance(item, LoadCase) for item in cases):
        raise ValueError("Supply at least one LoadCase or load mapping")
    if isinstance(soil, Mapping):
        soil = SoilProfile.from_dict(soil)
    if isinstance(groundwater, Mapping):
        groundwater = GroundwaterData(**groundwater)
    head = soil.top_level_m if head_level_m is None else head_level_m
    loads_kn = tuple(case.axial_force_kn for case in cases)
    if _prepared_schedule is None:
        schedule = capacity_schedule(
            max_depths_m, loads_kn, soil, head_level_m=head, groundwater=groundwater,
            soil_stiffness_factor=soil_stiffness_factor,
            concrete_unit_weight_kn_m3=concrete_unit_weight_kn_m3,
            self_weight_factor=self_weight_factor, **capacity_options)
    else:
        schedule = CapacitySchedule(loads_kn, tuple(
            replace(row, passes=tuple(q <= row.result.capacity for q in loads_kn))
            for row in _prepared_schedule.rows
            if row.depth_m <= max_depths_m.get(row.diameter_m, 0)
            and (required_depth_m is None or row.depth_m == required_depth_m)))

    general, materials, water, profiles = _alp_profiles(
        soil, groundwater, concrete_grade, soil_stiffness_factor, capacity_options)

    def evaluate(row: ScheduleRow, reports: list):
        pile = models.PileData(
            head_level_m=head, toe_level_m=row.toe_level_m, diameter_m=row.diameter_m
        )
        for load in cases:
            vertical = models.VerticalLoadData(
                axial_force_kn=load.axial_force_kn, input_basis="design",
                include_pile_self_weight=True, concrete_unit_weight_kn_m3=concrete_unit_weight_kn_m3,
                gamma_g_unfavourable=self_weight_factor, gamma_g_favourable=self_weight_factor,
            )
            action = models.LoadData(
                level_m=head, lateral_force_kn=load.lateral_force_kn,
                moment_kn_m=load.moment_kn_m, action_type="design", name=load.name,
            )
            for condition, profile, design in profiles:
                case = models.AnalysisInput(
                    general=general, materials=materials, pile=pile, soil=profile,
                    groundwater=water, loads=(action,), restraints=(), vertical_loads=vertical,
                    axial_design=design, rc_design=models.RCDesignData(enabled=False),
                )
                try:
                    report = analysis.analyze(case)
                except analysis.CollapseError as exc:
                    yield EquilibriumCheck(load, condition, "collapse", str(exc))
                    return
                except AxialCapacityError as exc:
                    yield EquilibriumCheck(load, condition, "axial_transfer_failure", str(exc))
                    return
                except (analysis.NonConvergenceError, LinAlgError, AxialConvergenceError) as exc:
                    yield EquilibriumCheck(load, condition, "nonconvergence", str(exc))
                    return
                if check_plain_concrete:
                    reports.append(report)
                # The axial solution is independent of the sign of the lateral N*y field.
                nodes = report.nodes
                design_movement = _settlement(
                    case, nodes.depth_below_head_m, nodes.axial_displacement_m, nodes.axial_force_kn
                )
                service_movement = None
                service_error = ""
                if load.service_axial_kn is not None:
                    # Service actions are supplied separately. Apply unfactored body weight once.
                    service_vertical = replace(
                        vertical, axial_force_kn=load.service_axial_kn,
                        min_axial_compressive_load_kn=load.service_axial_kn,
                        max_axial_compressive_load_kn=load.service_axial_kn,
                        self_weight_factor=1.0,
                    )
                    service_case = replace(case, vertical_loads=service_vertical)
                    mesh = analysis.build_mesh(service_case)
                    try:
                        service = analysis.solve_axial(service_case, mesh)
                    except (AxialCapacityError, AxialConvergenceError, LinAlgError) as exc:
                        service_error = str(exc)
                    else:
                        service_movement = _settlement(
                            service_case, mesh.depths_m, service.displacement_m, service.axial_force_kn
                        )
                yield EquilibriumCheck(
                    load, condition, "pass", design_settlement=design_movement,
                    service_settlement=service_movement, service_error=service_error,
                )

    def assess_sections(row, checks, reports):
        if __package__:
            from .sections import PlainSection, section_checks
        else:
            from sections import PlainSection, section_checks

        section = PlainSection(row.diameter_m, concrete_grade, pile_construction_factor)
        for case, report in zip(checks, reports, strict=True):
            points = tuple(section_checks(section, report))
            yield replace(
                case,
                structural=max(points, key=lambda point: point.severity),
                failures=tuple(point for point in points if not point.check.passed),
                section_points=points,
            )

    feasible = (row for row in schedule.rows if all(row.passes)
                and all(row.permits_lateral(c.lateral_force_kn, 0., 0., c.moment_kn_m) for c in cases)
                and (required_depth_m is None or row.depth_m == required_depth_m))
    trials = []
    for row in sorted(feasible, key=lambda row: (row.volume_m3, row.depth_m)):
        if stop_before is not None and stop_before(row):
            break
        reports = []
        checks = tuple(evaluate(row, reports))
        passed = all(check.status == "pass" for check in checks)
        if passed and check_plain_concrete:
            checks = tuple(assess_sections(row, checks, reports))
        trials.append(CandidateTrial(row, checks))
        if passed:
            yield PileSearch(row, tuple(trials), schedule)
            # Later options only need the rejected geotechnical trials.
            trials.pop()
    yield PileSearch(None, tuple(trials), schedule)
