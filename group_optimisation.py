"""Cost search for a candidate plan of vertical piles under a rigid cap."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from collections.abc import Mapping
import math

if __package__:
    from . import axial, cages
    from .rigid_cap import solve_rigid_cap, price_group, CapResponse
    from .group_lateral import lateral_cap, LateralResponse, LateralError
    from .reaction_search import search_reactions
    from .group_settlement import GroupPile, GroupSettlement, InvalidLayoutError, rigid_cap_settlement
else:
    import axial, cages
    from rigid_cap import solve_rigid_cap, price_group, CapResponse
    from group_lateral import lateral_cap, LateralResponse, LateralError
    from reaction_search import search_reactions
    from group_settlement import GroupPile, GroupSettlement, InvalidLayoutError, rigid_cap_settlement


@dataclass(frozen=True)
class GroupDesign:
    """Active arrays follow the one-based pile numbers in position_numbers."""
    position_numbers: tuple[int, ...]
    omitted_positions: tuple[int, ...]
    piles: tuple[GroupPile, ...]
    settlement: GroupSettlement
    design_reactions_kn: tuple[float, ...]
    prices: tuple[cages.PricedPile, ...]
    service_lateral: tuple[LateralResponse | CapResponse, ...] = ()
    design_lateral: tuple[LateralResponse | CapResponse, ...] = ()

    @property
    def required_design_moments_knm(self):
        """Total Mx, My required at the origin, including any tilt restraints."""
        if self.design_lateral and isinstance(self.design_lateral[0], CapResponse):
            actions = self.design_lateral[0].actions
            return (math.fsum(p.y_m*a[2]+a[3] for p,a in zip(self.piles, actions)),
                    math.fsum(-p.x_m*a[2]+a[4] for p,a in zip(self.piles, actions)))
        return (math.fsum(p.y_m*q for p, q in zip(self.piles, self.design_reactions_kn)),
                -math.fsum(p.x_m*q for p, q in zip(self.piles, self.design_reactions_kn)))

    @property
    def total_cost(self):
        return math.fsum(p.total_cost for p in self.prices)

    @property
    def duration_hours(self):
        """Sum of drilling times for one rig."""
        return math.fsum(p.duration_hours for p in self.prices)


@dataclass(frozen=True)
class GroupSearch:
    best: GroupDesign | None
    layouts_checked: int
    exhaustive: bool
    unresolved_layouts: int

    @property
    def status(self):
        if self.exhaustive and not self.unresolved_layouts:
            return "optimal" if self.best else "infeasible"
        return "best_found" if self.best else "no_verified_design"


def optimise_group(
    layout, total_load_kn, settlement_limit_mm, max_depths_m, soil, rates, *,
    g_surface_mpa, poisson, g_gradient_mpa_per_m=0.0, tip_to_base_ratio=1.0,
    group_radius_allowance_m=0.0, design_load_kn=None, pile_modulus_mpa=None,
    concrete_grade="C30/37", min_depth_m=0.25, max_length_ratio=None,
    allow_omissions=True, allow_rotation=True, moment_x_knm=0., moment_y_knm=0.,
    design_moment_x_knm=None, design_moment_y_knm=None,
    hx_kn=0., hy_kn=0., design_hx_kn=None, design_hy_kn=None, lateral_limit_mm=None,
    moment_z_knm=0., design_moment_z_knm=None, head_connection="pinned", allow_yaw=None,
    lateral_interaction=False,
    max_layouts=20000, method="reaction", cage_options=None, **axial_options,
) -> GroupSearch:
    """Minimise total installed cost using candidate (x,y) positions in metres.

    The net service load drives incremental settlement. The design total defaults
    to the same value. Both exclude pile weight. The cap rotates about x and y by default.
    Supply total moments about (0,0), Mx=sum(y Q), My=-sum(x Q). Design
    moments scale with the vertical load unless supplied separately. The
    settlement limit applies at every installed pile head. All heads are
    at ground level. Use cage_options for detailing inputs to design_diameters.
    hx_kn and hy_kn are horizontal service actions at head level. Design
    components default to scaling with vertical load. Free yaw defaults to
    allow_rotation. Supply moment_z_knm about the origin. head_connection
    selects pinned or fixed bending. Set lateral_interaction=True for PIGLET
    factors based on G(z) and Poisson ratio. For the old restrained yaw set allow_yaw=False.
    service_lateral and design_lateral give all soil and N*y cases. Fixed-head
    settlement and design_reactions_kn summarise the peak settlement and peak
    compressive reaction cases respectively. The bounded fixed-head search
    uses axial estimates for screening before six-DOF verification.
    lateral_limit_mm limits resultant service translation. For equal Z too,
    set allow_rotation=False (external restraints must resist overturning).
    Positions are optional unless allow_omissions=False. Omitted positions have
    no stiffness, weight or cost. Only installed piles count towards minimum
    depth and optional max_length_ratio. Ratios above four are extrapolations.
    The modulus override applies
    to cap interaction only. Set min_depth_m to the site's boring minimum.
    method="reaction" starts with equilibrium load sets. Use "geometry" to
    reproduce the original search. Small spaces use exact enumeration.
    max_layouts=None requests an exhaustive search, potentially exponential.
    """
    if method not in ("reaction", "geometry"):
        raise ValueError("method must be reaction or geometry")
    locations = tuple((axial._finite_real(x, "x_m"), axial._finite_real(y, "y_m"))
                      for x, y in layout)
    n = len(locations)
    if not n or len(set(locations)) != n:
        raise ValueError("Supply distinct pile coordinates")
    service = axial._positive_real(total_load_kn, "total_load_kn")
    design = service if design_load_kn is None else axial._positive_real(design_load_kn, "design_load_kn")
    mx = axial._finite_real(moment_x_knm, "moment_x_knm")
    my = axial._finite_real(moment_y_knm, "moment_y_knm")
    dx = mx * design / service if design_moment_x_knm is None else axial._finite_real(design_moment_x_knm, "design_moment_x_knm")
    dy = my * design / service if design_moment_y_knm is None else axial._finite_real(design_moment_y_knm, "design_moment_y_knm")
    if not allow_rotation and any((mx, my, dx, dy)):
        raise ValueError("Applied moments require allow_rotation=True")
    hx = axial._finite_real(hx_kn, "hx_kn")
    hy = axial._finite_real(hy_kn, "hy_kn")
    dhx = hx*design/service if design_hx_kn is None else axial._finite_real(design_hx_kn, "design_hx_kn")
    dhy = hy*design/service if design_hy_kn is None else axial._finite_real(design_hy_kn, "design_hy_kn")
    mz = axial._finite_real(moment_z_knm, "moment_z_knm")
    dz = mz*design/service if design_moment_z_knm is None else axial._finite_real(design_moment_z_knm, "design_moment_z_knm")
    fixed = head_connection == "fixed"
    if head_connection not in ("pinned", "fixed"):
        raise ValueError("Choose pinned or fixed head_connection")
    if allow_yaw is None:
        allow_yaw = allow_rotation
    if allow_yaw and not allow_rotation:
        raise ValueError("Free yaw requires allow_rotation=True")
    if not allow_yaw and (fixed or mz or dz):
        raise ValueError("Fixed heads and torsional loading require free cap rotations")
    if lateral_interaction and not allow_yaw:
        raise ValueError("Lateral interaction requires the free six-DOF cap")
    coupled = allow_yaw and (fixed or any((hx,hy,dhx,dhy,mz,dz)))
    lateral_limit = math.inf if lateral_limit_mm is None else axial._positive_real(lateral_limit_mm, "lateral_limit_mm")
    limit = axial._positive_real(settlement_limit_mm, "settlement_limit_mm")
    if max_layouts is not None and (type(max_layouts) is not int or max_layouts < 1):
        raise ValueError("max_layouts must be a positive integer or None")
    minimum = axial._positive_real(min_depth_m, "min_depth_m")
    ratio_limit = math.inf if max_length_ratio is None else axial._positive_real(max_length_ratio, "max_length_ratio")
    if ratio_limit < 1:
        raise ValueError("max_length_ratio must be at least 1")
    if isinstance(soil, Mapping):
        soil = axial.SoilProfile.from_dict(soil)
    if axial_options.get("head_level_m") not in (None, soil.top_level_m):
        raise ValueError("Group settlement requires fully embedded piles with heads at ground level")
    for diameter in max_depths_m:
        rates.duration_rate(diameter)
    ep = cages.models.MaterialSelection(concrete_grade=concrete_grade).concrete.elastic_modulus_mpa
    if pile_modulus_mpa is not None:
        ep = axial._positive_real(pile_modulus_mpa, "pile_modulus_mpa")
    details = dict(cage_options or {})
    if __package__:
        from .structural_schedule import structural_schedule
    else:
        from structural_schedule import structural_schedule
    structural_schedule(max_depths_m, concrete_grade=concrete_grade, **details)
    schedule = axial.capacity_schedule(max_depths_m, [0], soil,
        soil_stiffness_factor=details.get("soil_stiffness_factor",0.8), **axial_options)
    rows = sorted((r for r in schedule.rows if r.result.capacity >= 0 and r.depth_m >= minimum),
                  key=lambda r: (rates.base_cost(r), r.depth_m, r.diameter_m))
    if not rows or max(r.result.capacity for r in rows) * n < design:
        return GroupSearch(None, 0, True, 0)

    costs = [rates.base_cost(r) for r in rows]
    capacities = [r.result.capacity for r in rows]
    # Pinned heads have zero bending couple. Fixed heads can also mobilise
    # lateral pressure via moment transfer, so use the shear bound first.
    horizontal = [r.lateral_bound_kn if fixed else r.lateral_capacity_kn for r in rows]
    demand = math.hypot(dhx, dhy)
    radii = [math.hypot(x,y) for x,y in locations]
    if n*max(horizontal) + 1e-7 < demand or math.fsum(radii)*max(horizontal)+1e-7 < abs(dz):
        return GroupSearch(None, 0, True, 0)
    horizontal.append(0.)
    catalogue = range(len(rows))
    # -1 indexes the zero cost and resistance entries only, never a soil row.
    OMIT = -1
    costs.append(0.0)
    capacities.append(0.0)
    choices = range(OMIT if allow_omissions else 0, len(rows))
    seen = set()
    candidates = []
    unresolved = 0
    stopped = False

    def solve_cap(indices):
        piles = tuple(GroupPile(x, y, rows[k].depth_m, rows[k].diameter_m, ep)
                      for (x, y), k in zip(locations, indices) if k != OMIT)
        parameters = dict(
            allow_rotation=allow_rotation, g_surface_mpa=g_surface_mpa, poisson=poisson,
            g_gradient_mpa_per_m=g_gradient_mpa_per_m, tip_to_base_ratio=tip_to_base_ratio,
            group_radius_allowance_m=group_radius_allowance_m,
        )
        if fixed:
            # A two-pile fixed group can resist tilt through head bending.
            parameters["allow_rotation"] = False
            response = rigid_cap_settlement(piles, service, **parameters)
            return piles, response, tuple(q*design/service for q in response.reactions_kn)
        response = rigid_cap_settlement(piles, service, moment_x_knm=mx, moment_y_knm=my, **parameters)
        if design_moment_x_knm is None and design_moment_y_knm is None:
            reactions = tuple(q * (design / service) for q in response.reactions_kn)
        else:
            reactions = rigid_cap_settlement(
                piles, design, moment_x_knm=dx, moment_y_knm=dy, **parameters
            ).reactions_kn
        return piles, response, reactions

    def evaluate(indices):
        """Re-solve compatibility after every geometry change, before pricing."""
        nonlocal stopped, unresolved
        if indices in seen:
            return None
        if max_layouts is not None and len(seen) >= max_layouts:
            stopped = True
            return None
        seen.add(indices)
        active = tuple(k for k in indices if k != OMIT)
        if not active or (allow_rotation and len(active) < (2 if fixed else 3)):
            return None
        depths = [rows[k].depth_m for k in active]
        if max(depths) > ratio_limit * min(depths):
            return None
        if math.fsum(capacities[k] for k in indices) < design:
            return None
        if demand > math.fsum(horizontal[k] for k in active) + 1e-7:
            return None
        if abs(dz) > math.fsum(r*horizontal[k] for r,k in zip(radii,indices)) + 1e-7:
            return None
        try:
            piles, response, reactions = solve_cap(indices)
        except InvalidLayoutError:
            return None
        except ArithmeticError:
            unresolved += 1
            return None
        violation = max(response.max_settlement_mm / limit - 1, 0.0)
        violation += sum(max(0., -q - 1e-9) for q in response.reactions_kn) / service
        for k, load in zip(active, reactions):
            violation += max(-load, load - capacities[k], 0.0) / design
        cost = math.fsum(costs[k] for k in indices)
        if fixed and bounded:
            # Include moment equilibrium in the preliminary ranking if the
            # vertical-only system has sufficient rank.
            try:
                estimate = rigid_cap_settlement(piles, design, g_surface_mpa=g_surface_mpa,
                    poisson=poisson, g_gradient_mpa_per_m=g_gradient_mpa_per_m,
                    tip_to_base_ratio=tip_to_base_ratio, group_radius_allowance_m=group_radius_allowance_m,
                    moment_x_knm=dx, moment_y_knm=dy)
            except InvalidLayoutError:
                pass
            else:
                reactions = estimate.reactions_kn
                violation = sum(max(-q, q-capacities[k], 0.) for k,q in zip(active,reactions))/design
        if violation == 0 or (fixed and not bounded):
            candidates.append((cost, indices, piles, response, reactions))
        loads = iter(reactions)
        return (violation, cost, len(active)), tuple(
            next(loads) if k != OMIT else 0.0 for k in indices
        )

    bounded = max_layouts is not None and len(choices)**n > max_layouts
    if method == "reaction" and bounded:
        search_reactions(locations, design, dx, dy, allow_rotation and not (fixed and n == 2), allow_omissions,
                         rows, capacities, costs, max_layouts, evaluate)
        stopped = True  # The sampled reaction search cannot certify optimality.
    else:
        # Uniform designs seed the search. Reassign the cheapest adequate sizes
        # using each new reaction vector, stopping repeated states (including cycles).
        seeds = []
        for k in catalogue:
            if capacities[k] * n < design:
                continue
            indices = (k,) * n
            outcome = evaluate(indices)
            if stopped:
                break
            if outcome:
                seeds.append((outcome[0], indices, outcome[1]))
        if len(choices)**n > (max_layouts or math.inf):
            # Seed reduced groups too. A single removal may overload the others
            # even when a smaller group of longer piles would be much cheaper.
            if allow_omissions and not stopped:
                centre = tuple(math.fsum(axis)/n for axis in zip(*locations))
                order = [max(range(n), key=lambda i: math.dist(locations[i], centre))]
                distances = [math.inf] * n
                for count in range(1, n):
                    for i, point in enumerate(locations):
                        distances[i] = min(distances[i], math.dist(point, locations[order[-1]]))
                    for k in catalogue:
                        if capacities[k] * count < design:
                            continue
                        indices = tuple(k if i in order else OMIT for i in range(n))
                        outcome = evaluate(indices)
                        if stopped:
                            break
                        if outcome:
                            seeds.append((outcome[0], indices, outcome[1]))
                            if outcome[0][0] == 0:
                                break
                    if stopped:
                        break
                    order.append(max(range(n), key=distances.__getitem__))
            # Rotation can rule out widely spaced corner groups on moment balance.
            # Try minimum-count subsets at maximum capacity before resizing them.
            if allow_rotation and allow_omissions and not stopped:
                strongest = max(catalogue, key=capacities.__getitem__)
                capacity = capacities[strongest]
                count = max(3, math.ceil(design / capacity))
                slack = count * capacity - design
                if count < n and math.comb(n, count) <= max_layouts:
                    for subset in combinations(range(n), count):
                        # Deficits from maximum resistance must sum to slack.
                        # Their resultant lies within the group's bounding box.
                        for axis, target in enumerate((-dy, dx)):
                            coords = [locations[i][axis] for i in subset]
                            residual = capacity * math.fsum(coords) - target
                            if not min(coords)*slack - 1e-8 <= residual <= max(coords)*slack + 1e-8:
                                break
                        else:
                            indices = tuple(strongest if i in subset else OMIT for i in range(n))
                            outcome = evaluate(indices)
                            if outcome:
                                seeds.append((outcome[0], indices, outcome[1]))
                        if stopped or len(seen) >= max_layouts // 2:
                            break
            for score, indices, reactions in sorted(seeds)[:64 if allow_rotation else 4]:
                while not stopped:
                    # Dampen the update to avoid cycling between oversized and
                    # undersized sections at adjacent positions.
                    targets = [0.5 * (capacities[k] + q) for k, q in zip(indices, reactions)]
                    trial = tuple(OMIT if indices[i] == OMIT else next((k for k in catalogue if capacities[k] >= q), indices[i])
                                  for i, q in enumerate(targets))
                    outcome = evaluate(trial)
                    if outcome is None:
                        break
                    indices, reactions = trial, outcome[1]
                    seeds.append((outcome[0], indices, reactions))

            # Explore a change of diameter or depth at one position at a time.
            # Include short step increases so an overloaded neighbour can shed load.
            if seeds:
                score, current, _ = min(seeds)
                while not stopped:
                    move = current
                    for i in range(n):
                        for k in choices:
                            if score[0] == 0 and costs[k] > costs[current[i]]:
                                break
                            trial = current[:i] + (k,) + current[i+1:]
                            outcome = evaluate(trial)
                            if outcome and outcome[0] < score:
                                score, move = outcome[0], trial
                            if stopped:
                                break
                        if stopped:
                            break
                    if move == current:
                        break
                    current = move

    @lru_cache(maxsize=128)
    def price(k, load, shear):
        row = rows[k]
        case = axial.LoadCase(load, shear, 0.0)
        result = cages.design_diameters(
            {row.diameter_m: row.depth_m}, case, soil, rates=rates, concrete_grade=concrete_grade,
            required_depth_m=row.depth_m, _prepared_schedule=schedule, **details, **axial_options,
        )[row.diameter_m]
        if result.status in ("plain_pass", "reinforced"):
            return rates.price(result), result.uncertain
        return None, result.uncertain or result.status in ("unresolved", "section_unresolved")

    best = None

    def verify():
        nonlocal best, unresolved
        for base_cost, indices, piles, response, reactions in sorted(candidates):
            if best and base_cost > best.total_cost:
                break
            prices = []
            uncertain = False
            active = [k for k in indices if k != OMIT]
            if best and base_cost == best.total_cost:
                duration = math.fsum(p.length_m * rates.duration_rate(p.diameter_m) for p in piles)
                if (len(piles), duration) >= (len(best.piles), best.duration_hours):
                    continue
            sls = uls = ()
            if coupled:
                params = dict(axial_options, concrete_grade=concrete_grade,
                    soil_stiffness_factor=details.get("soil_stiffness_factor", 0.8),
                    g_surface_mpa=g_surface_mpa, poisson=poisson, head_connection=head_connection, lateral_interaction=lateral_interaction,
                    g_gradient_mpa_per_m=g_gradient_mpa_per_m, tip_to_base_ratio=tip_to_base_ratio,
                    group_radius_allowance_m=group_radius_allowance_m)
                factor = params.pop("self_weight_factor", 1.35)
                try:
                    uls = solve_rigid_cap(piles, soil, design, hx_kn=dhx, hy_kn=dhy,
                        moment_x_knm=dx, moment_y_knm=dy, moment_z_knm=dz,
                        self_weight_factor=factor, **params)
                    if any(q < 0 or q > capacities[k] for v in uls
                           for q,k in zip(v.reactions_kn, active)):
                        continue
                    if any(not rows[k].permits_lateral(x,y,cmx,cmy)
                           for v in uls for k,(x,y,_,cmx,cmy) in zip(active,v.actions)):
                        continue
                    sls = solve_rigid_cap(piles, soil, service, hx_kn=hx, hy_kn=hy,
                        moment_x_knm=mx, moment_y_knm=my, moment_z_knm=mz,
                        self_weight_factor=1., **params)
                    if any(v.movement_mm > lateral_limit or v.max_settlement_mm > limit
                           or min(v.reactions_kn) < -1e-9 for v in sls):
                        continue
                    prices = price_group([rows[k] for k in active], uls, schedule, rates,
                                         concrete_grade, **details)
                except LateralError:
                    unresolved += 1
                    continue
                if fixed:
                    from dataclasses import replace
                    worst = max(sls, key=lambda v: v.max_settlement_mm)
                    response = replace(response, settlement_mm=worst.translation_mm[2],
                        rotation_x_rad=worst.rotation_rad[0], rotation_y_rad=worst.rotation_rad[1],
                        reactions_kn=worst.reactions_kn, head_settlements_mm=tuple(h[2] for h in worst.head_mm))
                    reactions = max(uls, key=lambda v: max(v.reactions_kn)).reactions_kn
            elif hx or hy or dhx or dhy:
                params = dict(axial_options, concrete_grade=concrete_grade,
                              soil_stiffness_factor=details.get("soil_stiffness_factor", 0.8))
                try:
                    sls = lateral_cap(piles, response.reactions_kn, soil, hx, hy,
                                      **dict(params, self_weight_factor=1.))
                    if max(v.movement_mm for v in sls) > lateral_limit:
                        continue
                    uls = lateral_cap(piles, reactions, soil, dhx, dhy, **params)
                except LateralError:
                    unresolved += 1
                    continue
            for i, (k, load) in enumerate(zip(active, reactions)) if not coupled else ():
                # Conservative envelope for circular sections across both
                # drainage states and both N*y signs, checked in each state.
                shear = max((math.hypot(v.fx_kn[i], v.fy_kn[i]) for v in uls), default=0.)
                item, failed_solve = price(k, load, shear)
                uncertain |= failed_solve
                if item is None:
                    break
                prices.append(item)
            unresolved += int(uncertain)
            if len(prices) == len(active):
                installed = tuple(i for i,k in enumerate(indices, 1) if k != OMIT)
                omitted = tuple(i for i,k in enumerate(indices, 1) if k == OMIT)
                candidate = GroupDesign(installed, omitted, piles, response, reactions, tuple(prices), sls, uls)
                if best is None or (candidate.total_cost, len(piles), candidate.duration_hours) < (
                    best.total_cost, len(best.piles), best.duration_hours
                ):
                    best = candidate
        candidates.clear()

    verify()
    # A lower cost bound follows from the best bare cost per kN of resistance.
    maximum = max(capacities)
    unit_cost = min(c / q for c, q in zip(costs, capacities) if q > 0)
    nodes = 0
    def branch(prefix, capacity, cost):
        nonlocal nodes, stopped
        if stopped:
            return
        nodes += 1
        if max_layouts and nodes > max_layouts * max(50, n):
            stopped = True
            return
        if best and cost + max(0, design - capacity) * unit_cost > best.total_cost + 1e-8:
            return
        remaining = n - len(prefix)
        if capacity + remaining * maximum < design - 1e-9:
            return
        if remaining == 0:
            evaluate(prefix)
            if len(candidates) >= 128:
                verify()
            return
        for k in choices:
            if stopped or (best and cost + costs[k] + (remaining-1)*costs[choices.start] > best.total_cost + 1e-8):
                break
            branch(prefix + (k,), capacity + capacities[k], cost + costs[k])

    branch((), 0.0, 0.0)
    verify()
    return GroupSearch(best, len(seen), not stopped, unresolved)
