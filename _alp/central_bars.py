"""Passive, bonded central-bar types offered to the material search.

GEWI Plus values are nominal properties for a *reinforcing* threadbar. The
post-tensioning threadbar is deliberately outside this passive RC model.
Project certification, bond, couplers and corrosion protection need checking.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CentralReinforcementType:
    name: str
    yield_strength_mpa: float
    ultimate_strength_mpa: float
    elastic_modulus_mpa: float
    design_strain_limit: float
    material_factor: float
    diameters_mm: tuple[float, ...]
    areas_mm2: tuple[float, ...]
    masses_kg_m: tuple[float, ...]

    def area_mm2(self, diameter: float) -> float:
        return self.areas_mm2[self.diameters_mm.index(diameter)]

    def mass_kg_m(self, diameter: float) -> float:
        return self.masses_kg_m[self.diameters_mm.index(diameter)]


# DYWIDAG GEWI Plus reinforcing threadbar S670/800, nominal area/mass.
# Manufacturer properties: https://dywidag.com/downloads/dywidag-wr-e-f-gewi-gewi-threadbar/en
# The 1% design strain cap is a conservative software assumption; the project
# certificate/approval must establish the permitted strain and design factor.
GEWI_PLUS = CentralReinforcementType(
    "DYWIDAG GEWI Plus S670/800", 670.0, 800.0, 200_000.0, .01, 1.15,
    (18., 22., 25., 28., 30., 35., 43., 50., 57.5, 63.5, 75.),
    (254., 380., 491., 616., 707., 962., 1452., 1963., 2597., 3167., 4418.),
    (2., 2.98, 3.85, 4.83, 5.55, 7.55, 11.40, 15.40, 20.38, 24.86, 34.68),
)


def central_type(kind: str) -> CentralReinforcementType | None:
    if kind == "rebar":
        return None
    if kind == "gewi_plus_670":
        return GEWI_PLUS
    raise ValueError(f"unknown central reinforcement type {kind!r}")


def central_area_mm2(kind: str, diameter: float) -> float:
    product = central_type(kind)
    return product.area_mm2(diameter) if product else math.pi * diameter**2 / 4
