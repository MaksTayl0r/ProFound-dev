"""Deterministic one-dimensional mesh generation for the pile beam.

Levels use the project datum and decrease from pile head to toe.  Depths use
the finite-element convention and increase downward from zero at the head.
All discontinuities and point actions are retained as exact mesh nodes before
the remaining spans are divided to satisfy the requested maximum spacing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .models import (
    AnalysisInput,
    GroundwaterData,
    LoadData,
    PileData,
    RestraintData,
    SoilProfile,
)

FloatArray = NDArray[np.float64]


def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and greater than zero")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and greater than zero") from exc
    if not math.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return converted


def _maximum_node_count(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int):
        raise TypeError("max_nodes must be an integer")
    if value < 2:
        raise ValueError("max_nodes must be at least 2")
    return value


def _readonly(values: Sequence[float]) -> FloatArray:
    array = np.asarray(values, dtype=float).copy()
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PileMesh:
    """Ordered pile nodes in both datum-level and head-depth coordinates."""

    levels_m: FloatArray
    depths_m: FloatArray
    mandatory_levels_m: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        levels = np.asarray(self.levels_m, dtype=float)
        depths = np.asarray(self.depths_m, dtype=float)
        if levels.ndim != 1 or depths.ndim != 1 or levels.size != depths.size:
            raise ValueError(
                "levels_m and depths_m must be equal-length one-dimensional arrays"
            )
        if levels.size < 2:
            raise ValueError("a pile mesh requires at least two nodes")
        if not np.all(np.isfinite(levels)) or not np.all(np.isfinite(depths)):
            raise ValueError("mesh coordinates must be finite")
        if not np.all(np.diff(levels) < 0.0):
            raise ValueError("levels_m must be strictly descending from head to toe")
        if not np.all(np.diff(depths) > 0.0):
            raise ValueError("depths_m must be strictly increasing from head to toe")
        expected_depths = levels[0] - levels
        tolerance = 64.0 * np.finfo(float).eps * max(1.0, float(np.ptp(levels)))
        if not np.allclose(depths, expected_depths, rtol=0.0, atol=tolerance):
            raise ValueError("depths_m must equal head level minus each datum level")

        mandatory = tuple(float(level) for level in self.mandatory_levels_m)
        if any(not math.isfinite(level) for level in mandatory):
            raise ValueError("mandatory_levels_m must be finite")
        object.__setattr__(self, "levels_m", _readonly(levels))
        object.__setattr__(self, "depths_m", _readonly(depths))
        object.__setattr__(self, "mandatory_levels_m", mandatory)

    @property
    def node_count(self) -> int:
        return int(self.levels_m.size)

    @property
    def number_of_nodes(self) -> int:
        """Descriptive alias for :attr:`node_count`."""

        return self.node_count

    @property
    def element_lengths_m(self) -> FloatArray:
        return _readonly(np.diff(self.depths_m))

    @property
    def head_level_m(self) -> float:
        return float(self.levels_m[0])

    @property
    def toe_level_m(self) -> float:
        return float(self.levels_m[-1])

    def index_at_level(self, level_m: float, *, tolerance: float = 1.0e-9) -> int:
        """Return the unique node at ``level_m`` within an absolute tolerance."""

        try:
            level = float(level_m)
            atol = float(tolerance)
        except (TypeError, ValueError) as exc:
            raise ValueError("level_m and tolerance must be finite real numbers") from exc
        if not math.isfinite(level) or not math.isfinite(atol) or atol < 0.0:
            raise ValueError("level_m must be finite and tolerance must be non-negative")
        matches = np.flatnonzero(np.abs(self.levels_m - level) <= atol)
        if matches.size == 0:
            raise ValueError(
                f"level {level:g} m is not a mesh node within tolerance {atol:g} m"
            )
        if matches.size > 1:
            raise ValueError(
                f"level {level:g} m matches more than one mesh node within tolerance {atol:g} m"
            )
        return int(matches[0])


def _mandatory_levels(
    pile: PileData,
    soil: SoilProfile,
    groundwater: GroundwaterData,
    loads: Sequence[LoadData],
    restraints: Sequence[RestraintData],
) -> tuple[float, ...]:
    head = pile.head_level_m
    toe = pile.toe_level_m
    candidates = [head, toe, groundwater.water_level_m]
    for layer in soil.layers:
        candidates.extend((layer.top_level_m, layer.bottom_level_m))
    candidates.extend(load.level_m for load in loads)
    candidates.extend(restraint.level_m for restraint in restraints)

    # A set removes genuinely coincident actions without rounding any supplied
    # level.  Consequently every retained mandatory value appears bit-for-bit
    # in the generated array rather than being replaced by a nearby grid point.
    in_range = {float(level) for level in candidates if toe <= level <= head}
    in_range.update((head, toe))
    return tuple(sorted(in_range, reverse=True))


def generate_pile_mesh(
    pile: PileData,
    soil: SoilProfile,
    groundwater: GroundwaterData,
    loads: Sequence[LoadData] = (),
    restraints: Sequence[RestraintData] = (),
    *,
    max_spacing_m: float,
    max_nodes: int,
) -> PileMesh:
    """Generate a mesh from the individual validated input sections.

    Each interval between consecutive mandatory levels is divided uniformly.
    Dividing spans independently is necessary: inserting an off-grid layer or
    load level into a pre-existing regular grid can otherwise create a spacing
    that exceeds the user's limit.
    """

    if not isinstance(pile, PileData):
        raise TypeError("pile must be PileData")
    if not isinstance(soil, SoilProfile):
        raise TypeError("soil must be SoilProfile")
    if not isinstance(groundwater, GroundwaterData):
        raise TypeError("groundwater must be GroundwaterData")
    if not all(isinstance(item, LoadData) for item in loads):
        raise TypeError("every load must be LoadData")
    if not all(isinstance(item, RestraintData) for item in restraints):
        raise TypeError("every restraint must be RestraintData")
    spacing = _positive_finite(max_spacing_m, "max_spacing_m")
    capacity = _maximum_node_count(max_nodes)
    mandatory = _mandatory_levels(pile, soil, groundwater, loads, restraints)

    interval_counts = [
        max(1, math.ceil((upper - lower) / spacing - 1.0e-12))
        for upper, lower in zip(mandatory[:-1], mandatory[1:], strict=True)
    ]
    required_nodes = 1 + sum(interval_counts)
    if required_nodes > capacity:
        raise ValueError(
            f"max_nodes={capacity} is insufficient after retaining mandatory levels; "
            f"the mesh requires {required_nodes} nodes"
        )

    levels = [mandatory[0]]
    for upper, lower, element_count in zip(
        mandatory[:-1], mandatory[1:], interval_counts, strict=True
    ):
        gap = upper - lower
        # Generate only interior points arithmetically and append ``lower``
        # itself.  This is what preserves every mandatory level exactly.
        levels.extend(upper - gap * index / element_count for index in range(1, element_count))
        levels.append(lower)

    level_array = np.asarray(levels, dtype=float)
    depth_array = pile.head_level_m - level_array
    return PileMesh(level_array, depth_array, mandatory)


def build_mesh(case: AnalysisInput) -> PileMesh:
    """Generate the complete pile mesh for an :class:`AnalysisInput` case."""

    if not isinstance(case, AnalysisInput):
        raise TypeError("case must be AnalysisInput")
    return generate_pile_mesh(
        case.pile,
        case.soil,
        case.groundwater,
        case.loads,
        case.restraints,
        max_spacing_m=case.general.max_node_spacing_m,
        max_nodes=case.general.max_nodes,
    )


# Natural aliases retained for callers that prefer generation terminology.
generate_mesh = build_mesh
Mesh = PileMesh


__all__ = [
    "Mesh",
    "PileMesh",
    "build_mesh",
    "generate_mesh",
    "generate_pile_mesh",
]
