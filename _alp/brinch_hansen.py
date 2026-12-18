"""Brinch Hansen (1961) passive-resistance coefficients for lateral piles."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

CoefficientValue: TypeAlias = float | NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BrinchHansenCoefficients:
    """Frictional (``kq``) and cohesive (``kc``) resistance coefficients."""

    kq: CoefficientValue
    kc: CoefficientValue


@dataclass(frozen=True, slots=True)
class BrinchHansenCoefficientLimits:
    """Coefficient values at the ground surface and at infinite depth."""

    surface: BrinchHansenCoefficients
    asymptotic: BrinchHansenCoefficients

    def __iter__(self) -> Iterator[BrinchHansenCoefficients]:
        """Allow the natural ``surface, asymptotic = limits`` shorthand."""

        yield self.surface
        yield self.asymptotic


def _validated_angle(friction_angle_deg: ArrayLike) -> NDArray[np.float64]:
    try:
        angle = np.asarray(friction_angle_deg, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("friction_angle_deg must contain real numbers") from exc
    if np.any(~np.isfinite(angle)):
        raise ValueError("friction_angle_deg must be finite")
    if np.any((angle < 0.0) | (angle > 60.0)):
        raise ValueError("friction_angle_deg must be in the range [0, 60]")
    return np.asarray(np.deg2rad(angle), dtype=float)


def _validated_inputs(
    friction_angle_deg: ArrayLike, depth_ratio: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    phi = _validated_angle(friction_angle_deg)
    try:
        ratio = np.asarray(depth_ratio, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("depth_ratio must contain real numbers") from exc
    if np.any(~np.isfinite(ratio)):
        raise ValueError("depth_ratio must be finite")
    if np.any(ratio < 0.0):
        raise ValueError("depth_ratio must be greater than or equal to zero")
    try:
        phi_broadcast, ratio_broadcast = np.broadcast_arrays(phi, ratio)
    except ValueError as exc:
        raise ValueError(
            "friction_angle_deg and depth_ratio must have broadcast-compatible shapes"
        ) from exc
    return np.asarray(phi_broadcast), np.asarray(ratio_broadcast)


def _limits_arrays(
    phi: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate equations 4-5 and 12-16 using radians internally."""

    tan_phi = np.tan(phi)
    zero_friction = phi == 0.0

    # asinh(tan(phi)) is exactly log(tan(pi/4 + phi/2)) and remains
    # accurate near phi=0, unlike evaluating the shifted tangent directly.
    log_tan_passive = np.arcsinh(tan_phi)
    log_cos_phi = np.log(np.cos(phi))
    log_passive = (0.5 * np.pi + phi) * tan_phi + log_cos_phi + log_tan_passive
    log_active = -(0.5 * np.pi - phi) * tan_phi + log_cos_phi - log_tan_passive

    # Equation 4 is written this way to avoid subtracting nearly equal terms.
    kq_surface = np.exp(log_active) * np.expm1(log_passive - log_active)

    kc_surface = np.empty_like(phi)
    np.divide(
        np.expm1(log_passive),
        tan_phi,
        out=kc_surface,
        where=~zero_friction,
    )
    kc_surface[zero_friction] = 1.0 + 0.5 * np.pi

    nc = np.empty_like(phi)
    np.divide(
        np.expm1(np.pi * tan_phi + 2.0 * log_tan_passive),
        tan_phi,
        out=nc,
        where=~zero_friction,
    )
    nc[zero_friction] = 2.0 + np.pi

    depth_factor = 1.58 + 4.09 * tan_phi**4
    kc_asymptotic = nc * depth_factor
    earth_pressure_at_rest = 1.0 - np.sin(phi)
    kq_asymptotic = kc_asymptotic * earth_pressure_at_rest * tan_phi
    return kq_surface, kc_surface, kq_asymptotic, kc_asymptotic


def _public_value(value: NDArray[np.float64]) -> CoefficientValue:
    """Return Python floats for scalar calls and arrays for vectorized calls."""

    if value.ndim == 0:
        return float(value)
    return np.asarray(value, dtype=float)


def coefficient_limits(
    friction_angle_deg: ArrayLike,
) -> BrinchHansenCoefficientLimits:
    """Return surface and infinite-depth coefficients for friction angle(s).

    ``friction_angle_deg`` may be a scalar or any NumPy-compatible array and
    must lie in ``[0, 60]`` degrees, the applicability range stated in the
    public modelling reference.
    """

    phi = _validated_angle(friction_angle_deg)
    kq_surface, kc_surface, kq_asymptotic, kc_asymptotic = _limits_arrays(phi)
    return BrinchHansenCoefficientLimits(
        surface=BrinchHansenCoefficients(_public_value(kq_surface), _public_value(kc_surface)),
        asymptotic=BrinchHansenCoefficients(
            _public_value(kq_asymptotic), _public_value(kc_asymptotic)
        ),
    )


def brinch_hansen_coefficients(
    friction_angle_deg: ArrayLike, depth_ratio: ArrayLike
) -> BrinchHansenCoefficients:
    """Return Brinch Hansen coefficients at normalized depth ``z / D``.

    Parameters accept broadcast-compatible scalars or arrays.  The friction
    angle is in degrees and ``depth_ratio`` is the non-negative ratio of depth
    below ground level to the pile's effective width (diameter for a circle).
    """

    phi, ratio = _validated_inputs(friction_angle_deg, depth_ratio)
    kq_surface, kc_surface, kq_asymptotic, kc_asymptotic = _limits_arrays(phi)

    sin_transition = np.sin(0.25 * np.pi + 0.5 * phi)
    zero_friction = phi == 0.0

    aq = np.zeros_like(phi)
    np.divide(
        kq_surface,
        kq_asymptotic - kq_surface,
        out=aq,
        where=~zero_friction,
    )
    aq *= (1.0 - np.sin(phi)) * np.sin(phi) / sin_transition
    ac = kc_surface / (kc_asymptotic - kc_surface) * 2.0 * sin_transition

    # Equations 17 and 19, rearranged so very large depth ratios approach the
    # asymptotes without producing an indeterminate infinity/infinity ratio.
    q_fraction = 1.0 - 1.0 / (1.0 + aq * ratio)
    c_fraction = 1.0 - 1.0 / (1.0 + ac * ratio)
    kq = kq_surface + (kq_asymptotic - kq_surface) * q_fraction
    kc = kc_surface + (kc_asymptotic - kc_surface) * c_fraction
    return BrinchHansenCoefficients(_public_value(kq), _public_value(kc))


__all__ = [
    "BrinchHansenCoefficientLimits",
    "BrinchHansenCoefficients",
    "brinch_hansen_coefficients",
    "coefficient_limits",
]
