"""Built-in structural material data used by the lateral-pile model.

Units are deliberately part of every public field name: stresses and elastic
moduli are in MPa, strains are dimensionless, and unit weights are in kN/m3.
The values are material properties and factors only; this module does not
perform reinforced-concrete member capacity design.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from types import MappingProxyType


def _require_positive(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    if not isfinite(float(value)) or value <= 0:
        raise ValueError(f"{field_name} must be finite and greater than zero")


@dataclass(frozen=True)
class ConcreteMaterial:
    """Characteristic concrete properties for analysis and later reporting.

    ``shear_strength_mpa`` is a nominal material reference value.  Actual pile
    shear resistance depends on section geometry and reinforcement and is
    intentionally outside this clean-room analysis model.
    """

    name: str
    compressive_strength_mpa: float
    cube_compressive_strength_mpa: float
    tensile_strength_mpa: float
    flexural_strength_mpa: float
    shear_strength_mpa: float
    elastic_modulus_mpa: float
    poisson_ratio: float = 0.20
    unit_weight_kn_m3: float = 25.0
    material_factor: float = 1.50
    compression_coefficient: float = 0.85

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        for field_name in (
            "compressive_strength_mpa",
            "cube_compressive_strength_mpa",
            "tensile_strength_mpa",
            "flexural_strength_mpa",
            "shear_strength_mpa",
            "elastic_modulus_mpa",
            "unit_weight_kn_m3",
            "material_factor",
            "compression_coefficient",
        ):
            _require_positive(getattr(self, field_name), field_name)
        if isinstance(self.poisson_ratio, bool) or not isinstance(
            self.poisson_ratio, (int, float)
        ):
            raise TypeError("poisson_ratio must be a real number")
        if not isfinite(float(self.poisson_ratio)) or not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be finite and in the range [0, 0.5)")

    @property
    def shear_modulus_mpa(self) -> float:
        """Elastic shear modulus derived from Young's modulus and Poisson ratio."""

        return self.elastic_modulus_mpa / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def partial_factor_gamma_c(self) -> float:
        """Conventional name for the stored concrete material factor."""

        return self.material_factor

    @property
    def alpha_cc(self) -> float:
        return self.compression_coefficient


@dataclass(frozen=True)
class SteelMaterial:
    """Characteristic reinforcing-steel properties.

    The yield and ultimate values can be used by a separate capacity module;
    the present software only uses the elastic modulus in pile analysis.
    """

    name: str
    yield_strength_mpa: float
    ultimate_strength_mpa: float
    elastic_modulus_mpa: float = 200_000.0
    poisson_ratio: float = 0.30
    ultimate_strain: float = 0.05
    unit_weight_kn_m3: float = 78.5
    material_factor: float = 1.15

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        for field_name in (
            "yield_strength_mpa",
            "ultimate_strength_mpa",
            "elastic_modulus_mpa",
            "ultimate_strain",
            "unit_weight_kn_m3",
            "material_factor",
        ):
            _require_positive(getattr(self, field_name), field_name)
        if self.ultimate_strength_mpa < self.yield_strength_mpa:
            raise ValueError("ultimate_strength_mpa must not be below yield strength")
        if isinstance(self.poisson_ratio, bool) or not isinstance(
            self.poisson_ratio, (int, float)
        ):
            raise TypeError("poisson_ratio must be a real number")
        if not isfinite(float(self.poisson_ratio)) or not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be finite and in the range [0, 0.5)")

    @property
    def shear_modulus_mpa(self) -> float:
        return self.elastic_modulus_mpa / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def shear_yield_strength_mpa(self) -> float:
        """Von Mises shear-yield stress, provided as a material property only."""

        return self.yield_strength_mpa / sqrt(3.0)

    @property
    def partial_factor_gamma_s(self) -> float:
        """Conventional name for the stored reinforcing-steel material factor."""

        return self.material_factor


def _concrete(
    name: str,
    cylinder_mpa: float,
    cube_mpa: float,
    tensile_mpa: float,
    elastic_modulus_mpa: float,
) -> ConcreteMaterial:
    # Flexural cracking is represented conservatively by the mean axial tensile
    # strength.  The nominal shear reference follows 0.18*fck^(1/3); neither is
    # a substitute for section-specific reinforced-concrete capacity checks.
    return ConcreteMaterial(
        name=name,
        compressive_strength_mpa=cylinder_mpa,
        cube_compressive_strength_mpa=cube_mpa,
        tensile_strength_mpa=tensile_mpa,
        flexural_strength_mpa=tensile_mpa,
        shear_strength_mpa=0.18 * cylinder_mpa ** (1.0 / 3.0),
        elastic_modulus_mpa=elastic_modulus_mpa,
    )


# Common normal-weight concrete grades.  Names use the cylinder/cube convention;
# values are characteristic/mean SI properties suitable for elastic analysis.
CONCRETE_LIBRARY: Mapping[str, ConcreteMaterial] = MappingProxyType(
    {
        grade.name: grade
        for grade in (
            _concrete("C20/25", 20.0, 25.0, 2.2, 30_000.0),
            _concrete("C25/30", 25.0, 30.0, 2.6, 31_000.0),
            _concrete("C28/35", 28.0, 35.0, 2.77, 32_308.0),
            _concrete("C30/37", 30.0, 37.0, 2.9, 33_000.0),
            _concrete("C35/45", 35.0, 45.0, 3.2, 34_000.0),
            _concrete("C40/50", 40.0, 50.0, 3.5, 35_000.0),
            _concrete("C45/55", 45.0, 55.0, 3.8, 36_000.0),
            _concrete("C50/60", 50.0, 60.0, 4.1, 37_000.0),
        )
    }
)


STEEL_LIBRARY: Mapping[str, SteelMaterial] = MappingProxyType(
    {
        grade.name: grade
        for grade in (
            SteelMaterial("B400B", 400.0, 440.0, ultimate_strain=0.05),
            SteelMaterial("B500A", 500.0, 525.0, ultimate_strain=0.025),
            SteelMaterial("B500B", 500.0, 540.0, ultimate_strain=0.05),
            SteelMaterial("B500C", 500.0, 575.0, ultimate_strain=0.075),
        )
    }
)

# Equivalent conventional names, useful to callers enumerating grade choices.
CONCRETE_GRADES = CONCRETE_LIBRARY
STEEL_GRADES = STEEL_LIBRARY


def _lookup_case_insensitive(
    library: Mapping[str, ConcreteMaterial | SteelMaterial],
    name: str,
    material_kind: str,
) -> ConcreteMaterial | SteelMaterial:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{material_kind} grade must be a non-empty string")
    requested = name.strip().casefold()
    for key, material in library.items():
        if key.casefold() == requested:
            return material
    available = ", ".join(library)
    raise ValueError(f"unknown {material_kind} grade {name!r}; available grades: {available}")


def get_concrete(name: str) -> ConcreteMaterial:
    """Return a concrete grade by name (case-insensitive)."""

    material = _lookup_case_insensitive(CONCRETE_LIBRARY, name, "concrete")
    assert isinstance(material, ConcreteMaterial)
    return material


def get_steel(name: str) -> SteelMaterial:
    """Return a reinforcing-steel grade by name (case-insensitive)."""

    material = _lookup_case_insensitive(STEEL_LIBRARY, name, "steel")
    assert isinstance(material, SteelMaterial)
    return material


def available_concrete_grades() -> tuple[str, ...]:
    return tuple(CONCRETE_LIBRARY)


def available_steel_grades() -> tuple[str, ...]:
    return tuple(STEEL_LIBRARY)


__all__ = [
    "ConcreteMaterial",
    "SteelMaterial",
    "CONCRETE_GRADES",
    "CONCRETE_LIBRARY",
    "STEEL_GRADES",
    "STEEL_LIBRARY",
    "available_concrete_grades",
    "available_steel_grades",
    "get_concrete",
    "get_steel",
]
