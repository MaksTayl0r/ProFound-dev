"""Staged perimeter cage and circular link design for each bored diameter."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
import numpy as np

if __package__:
    from . import axial
    from ._alp import models, rc_cage as rc
else:
    import axial
    from _alp import models, rc_cage as rc


@dataclass(frozen=True)
class Cage:
    bar_count: int
    bar_mm: float
    length_m: float
    anchorage_m: float
    shear_shift_m: float
    main_kg: float
    link_mm: float
    pitch_mm: float
    link_count: int
    links_kg: float
    lever_arm_mm: float
    nm_utilisation: float
    shear_utilisation: float

    @property
    def total_kg(self):
        return self.main_kg + self.links_kg


@dataclass(frozen=True)
class DiameterDesign:
    search: axial.PileSearch
    status: str
    cage: Cage | None = None
    detail: str = ""
    uncertain: bool = False


@dataclass(frozen=True)
class _SectionCase:
    pile: models.PileData
    materials: models.MaterialSelection
    rc_design: models.RCDesignData


def _kg_per_m(diameter_mm):
    return 7850 * math.pi * (diameter_mm / 2000)**2


def _layouts(case, axial_forces, cutoff):
    """Enumerate all detailing-valid main cages at each actual link diameter."""
    design = case.rc_design
    grade = case.materials.steel_grade
    minimum = rc._minimum_longitudinal_area_mm2(case, axial_forces, grade)
    diameter_mm = 1000 * case.pile.diameter_m
    for bar in case.materials.main_bar_diameters_mm:
        anchorage = rc._design_anchorage_length_m(case, bar, grade)
        # Clear chord >= 100 mm also bounds the number of bars on the circle.
        max_count = math.floor(math.pi * diameter_mm / (100 + bar))
        for count in range(6, max_count + 1):
            # Hold the cage length fixed while ranking links. The thinnest
            # catalogue link gives the upper bound on z for this main bar.
            radius = diameter_mm / 2
            inner = radius - design.clear_cover_mm - min(case.materials.shear_bar_diameters_mm) - bar / 2
            max_z = 0.77 * (radius + 2 * inner / math.pi)
            shift = max_z * 2.5 / 2000
            length = cutoff + anchorage + shift
            mass = count * _kg_per_m(bar) * length
            for link in sorted(case.materials.shear_bar_diameters_mm):
                if not rc._longitudinal_detailing_ok(case, count, bar, link, minimum)[0]:
                    continue
                spec = replace(design, bar_count=count, bar_diameter_mm=bar,
                               shear_bar_radius_mm=link / 2)
                trial = replace(case, rc_design=spec)
                geometry = rc._orr_shear_geometry(trial)
                yield mass, length, anchorage, shift, trial, geometry


def _nm_utilisation(section, material, spec, actions):
    """Check both symmetry-distinct compression chords at each axial force."""
    moments = {}
    for point in actions:
        n = point.axial_kn
        moments[n] = max(moments.get(n, 0.0), abs(point.moment_kn_m))
    demands = sorted(moments.items(), key=lambda item: -item[1])
    worst = 0.0
    # The normal to the neutral axis points through a bar or midway between bars.
    for angle in (90.0, 90.0 + 180.0 / spec.bar_count):
        rotated = rc.Section(shape="circle", diameter=section.diameter,
                             bars=section.bars.tolist(), resolution=spec.resolution,
                             neutral_axis_deg=angle)
        calc = rc.Calculator(rotated, material, "parabola")
        low, high = calc.axial_limits()
        for n, moment in demands:
            target = n * 1000 / calc.n_scale
            if not low[0] <= target <= high[0]:
                return math.inf
            response, _ = calc.at_axial(target, 1, max_starts=2)
            resistance = response[1] * calc.m_scale / 1e6
            if resistance <= 0 or moment > resistance:
                return math.inf
            worst = max(worst, moment / resistance)
    return float(worst)


def _links(trial, geometry, material, actions, length):
    spec = trial.rc_design
    link = 2 * spec.shear_bar_radius_mm
    circumference = 2 * math.pi * geometry["r_sv"] / 1000
    shears = {}
    for point in actions:
        n = point.axial_kn
        shears[n] = max(shears.get(n, 0.0), abs(point.shear_kn))
    for pitch in sorted(spec.optimiser_shear_spacings_mm, reverse=True):
        if not rc._transverse_detailing_ok(
            trial, spec.bar_diameter_mm, link, pitch, spec.shear_steel_grade
        )[0]:
            continue
        case = replace(trial, rc_design=replace(spec, shear_spacing_mm=pitch))
        worst = 0.0
        for n, shear in shears.items():
            capacity = rc._shear_capacity_at(case, material, geometry, n)[0]
            if capacity <= 0 or shear > capacity:
                break
            worst = max(worst, shear / capacity)
        else:
            count = math.ceil(1000 * length / pitch) + 1
            return pitch, count, count * circumference * _kg_per_m(link), float(worst)
    return None


def structural_build(diameter, materials, design):
    if __package__:
        from .structural_schedule import build
    else:
        from structural_schedule import build
    return build(diameter,materials,design)


def design_cage(search, materials, design, *, minimise_total=False):
    """One continuous cage from the head, including all intervening nodes."""
    row = search.candidate
    if row is None:
        status = "unresolved" if search.unresolved else "no_geotechnical_candidate"
        return DiameterDesign(search, status)
    depths = search.reinforcement_depths_m
    if depths is None:
        raise ValueError("Plain section assessment required for cage design")
    if not depths:
        return DiameterDesign(search, "plain_pass")
    scheduled = structural_build(row.diameter_m, materials, design)
    points = [p for check in search.trials[-1].checks for p in check.section_points]
    forces = tuple(p.check.axial_kn for p in points)
    minimum = rc._minimum_longitudinal_area_mm2(
        _SectionCase(models.PileData(diameter_m=row.diameter_m),materials,design),
        forces,materials.steel_grade)
    def candidates():
        for layout in scheduled.layouts:
            if layout.steel_mm2 < minimum-1e-7:
                continue
            length = max(depths)+layout.anchorage_m+layout.shift_m
            yield layout.main_kg_m*length,length,layout
    best = None
    reason = "No detailing-valid cage in the catalogue"
    for mass,length,layout in sorted(candidates(),key=lambda value:value[0]):
        if best is not None and mass > (best.total_kg if minimise_total else best.main_kg):
            break
        if length + design.clear_cover_mm / 1000 > row.depth_m:
            reason = "Insufficient depth for straight anchorage, shear shift and toe cover"
            continue
        actions = [p.check for p in points if p.depth_m <= length+1e-9]
        n,v,m = np.array([(p.axial_kn,abs(p.shear_kn),abs(p.moment_kn_m)) for p in actions]).T
        lo,hi = layout.envelopes[0].axial_range_kn
        if n.min()<lo or n.max()>hi:
            reason = "Axial resistance exceeded"
            continue
        for env in layout.envelopes:
            pitch = env.pitch_mm
            count = math.ceil(1000*length/pitch)+1
            bars,bar,link = layout.key
            circumference = 2*math.pi*layout.geometry["r_sv"]/1000
            links_kg = count*circumference*_kg_per_m(link)
            if best is not None and mass + links_kg >= best.total_kg:
                break
            vs,ms = env.limits(n)
            if np.any(m>ms):
                reason = "N-M capacity exceeded"
                break  # Same chord curves for all pitches.
            if np.any(v>vs):
                reason = "No detailing-valid link arrangement passes Orr shear"
                continue
            nm = np.divide(m,ms,out=np.zeros_like(m),where=ms>0).max()
            shear = np.divide(v,vs,out=np.zeros_like(v),where=vs>0).max()
            best = Cage(bars,bar,length,layout.anchorage_m,layout.shift_m,mass,
                        link,pitch,count,links_kg,layout.geometry["z"],float(nm),float(shear))
            break
    if best is None:
        return DiameterDesign(search, "no_cage", detail=reason)
    return DiameterDesign(search, "reinforced", best)


def design_diameters(
    max_depths_m, loads, soil, *, concrete_grade="C30/37", steel_grade="B500B",
    clear_cover_mm=70.0, pile_construction_factor=1.1,
    main_bar_diameters_mm=(16, 20, 25, 32, 40), link_diameters_mm=(8, 10, 12, 16),
    link_spacings_mm=(400, 350, 300, 250, 225, 200, 175, 150, 125),
    max_workers=None, rates: PileRates | None = None, **options,
) -> dict[float, DiameterDesign]:
    """Design the shortest verified pile for each diameter concurrently.

    Provide one LoadCase or a sequence of simultaneous-action cases. Each
    diameter must pass all cases. Weights exclude laps, hooks and projections.
    By default optimise main steel first, then links. With rates, minimise
    total installed material and boring cost over the feasible depth grid.
    """
    if not max_depths_m:
        raise ValueError("Supply at least one diameter and maximum depth")
    if isinstance(loads, (axial.LoadCase, dict)):
        loads = (loads,)
    loads = tuple(loads)
    materials = models.MaterialSelection(
        concrete_grade=concrete_grade, steel_grade=steel_grade,
        main_bar_diameters_mm=main_bar_diameters_mm, shear_bar_diameters_mm=link_diameters_mm,
    )
    design = models.RCDesignData(
        clear_cover_mm=clear_cover_mm, pile_construction_factor=pile_construction_factor,
        shear_reinforcement_type="links", shear_steel_grade=steel_grade,
        optimiser_shear_spacings_mm=link_spacings_mm,
    )

    for diameter in max_depths_m:
        structural_build(diameter,materials,design)

    def solve(item):
        diameter, limit = item
        best = None
        rejected = None
        uncertain = False

        def stop_before(row):
            # Per diameter, base cost and duration cannot decrease with depth.
            return best is not None and rates.base_cost(row) >= best.total_cost

        searches = axial.iter_piles(
            {diameter: limit}, loads, soil, concrete_grade=concrete_grade,
            pile_construction_factor=pile_construction_factor, check_plain_concrete=True,
            stop_before=stop_before if rates is not None else None, **options,
        )
        for search in searches:
            uncertain |= bool(search.unresolved)
            if search.candidate is None:
                break
            candidate = design_cage(search, materials, design, minimise_total=rates is not None)
            if rates is None:
                return diameter, candidate
            if candidate.status not in ("reinforced", "plain_pass"):
                uncertain |= candidate.status == "section_unresolved"
                if rejected is None:
                    rejected = candidate
                continue
            price = rates.price(candidate)
            if best is None or price.rank < best.rank:
                best = price
        chosen = best.design if best else rejected
        if chosen is None:
            chosen = design_cage(search, materials, design)
        return diameter, replace(chosen, uncertain=uncertain)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(pool.map(solve, max_depths_m.items()))


@dataclass(frozen=True)
class PileRates:
    """Use one currency throughout. Diameter keys are metres, time is hours."""

    concrete_per_m3: float
    steel_per_tonne: float
    boring_per_m: Mapping[float, float]
    hours_per_m: float | Mapping[float, float]

    def __post_init__(self):
        axial._nonnegative_real(self.concrete_per_m3, "concrete_per_m3")
        axial._nonnegative_real(self.steel_per_tonne, "steel_per_tonne")
        if not isinstance(self.boring_per_m, Mapping):
            raise TypeError("boring_per_m must map diameters to rates")
        for diameter, rate in self.boring_per_m.items():
            axial._positive_real(diameter, "diameter_m")
            axial._nonnegative_real(rate, "boring_per_m")
        if isinstance(self.hours_per_m, Mapping):
            for diameter, rate in self.hours_per_m.items():
                axial._positive_real(diameter, "diameter_m")
                axial._nonnegative_real(rate, "hours_per_m")
        else:
            axial._nonnegative_real(self.hours_per_m, "hours_per_m")

    def duration_rate(self, diameter):
        if diameter not in self.boring_per_m:
            raise ValueError(f"Missing boring rate for {diameter:g} m")
        if isinstance(self.hours_per_m, Mapping):
            if diameter not in self.hours_per_m:
                raise ValueError(f"Missing hours per metre for {diameter:g} m")
            return self.hours_per_m[diameter]
        return self.hours_per_m

    def base_cost(self, row):
        return (self.concrete_per_m3 * row.volume_m3
                + self.boring_per_m[row.diameter_m] * row.depth_m)

    def price(self, design):
        if design.status not in ("reinforced", "plain_pass"):
            raise ValueError("Only verified designs can be priced")
        row = design.search.candidate
        steel_kg = design.cage.total_kg if design.cage else 0.0
        return PricedPile(
            design, row.diameter_m, row.depth_m, row.volume_m3, steel_kg,
            self.concrete_per_m3 * row.volume_m3,
            self.steel_per_tonne * (steel_kg / 1000),
            self.boring_per_m[row.diameter_m] * row.depth_m,
            self.duration_rate(row.diameter_m) * row.depth_m,
        )


@dataclass(frozen=True)
class PricedPile:
    design: DiameterDesign
    diameter_m: float
    depth_m: float
    concrete_m3: float
    steel_kg: float
    concrete_cost: float
    steel_cost: float
    boring_cost: float
    duration_hours: float

    @property
    def total_cost(self):
        return self.concrete_cost + self.boring_cost + self.steel_cost

    @property
    def rank(self):
        return self.total_cost, self.duration_hours, self.depth_m, self.diameter_m


@dataclass(frozen=True)
class LoadEstimate:
    load: axial.LoadCase
    best: PricedPile | None
    by_diameter: dict[float, DiameterDesign]
    alternatives: tuple[PricedPile, ...]
    unresolved_diameters_m: tuple[float, ...]


def cheapest_piles(max_depths_m, loads, soil, rates: PileRates, **options):
    """Return one estimate per input case, preserving order and duplicate names.

    Search the 0.25 m grid independently for each load. Duration breaks cost
    ties. No hourly charge is added. A missing winner means no verified design.
    """
    if not max_depths_m:
        raise ValueError("Supply at least one diameter and maximum depth")
    for diameter in max_depths_m:
        rates.duration_rate(diameter)
    if isinstance(loads, (axial.LoadCase, Mapping)):
        loads = (loads,)
    cases = tuple(axial.LoadCase(**load) if isinstance(load, Mapping) else load for load in loads)
    if not cases or not all(isinstance(load, axial.LoadCase) for load in cases):
        raise ValueError("Supply at least one LoadCase or load mapping")
    estimates = []
    for load in cases:
        unresolved = set()
        designs = design_diameters(max_depths_m, load, soil, rates=rates, **options)
        verified = []
        for diameter, design in designs.items():
            if design.status in ("reinforced", "plain_pass"):
                verified.append(rates.price(design))
            if design.status in ("unresolved", "section_unresolved") or design.uncertain:
                unresolved.add(diameter)
        verified.sort(key=lambda pile: pile.rank)
        estimates.append(LoadEstimate(
            load, verified[0] if verified else None, designs, tuple(verified), tuple(sorted(unresolved))
        ))
    return tuple(estimates)
