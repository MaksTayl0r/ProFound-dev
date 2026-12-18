"""Randolph, PIGLET 6.2 §§5.1–5.2 and 7.2, equations 18–27.

The elastic reference here is the initial ALP flexibility, not PIGLET's
isolated-pile approximation. Mixed sections use reciprocal geometric means.
Axes at each head are (ux, slope_x, uy, slope_y), dropping slopes for pins.
"""
import math
import warnings
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import block_diag


def critical(pile, ei, g0, gradient, nu):
    """Critical length (m) and directional interaction scale (m)."""
    d = pile.diameter_m
    ep = 64 * ei / (1000 * math.pi * d**4)
    def g(z):
        return (1 + 0.75 * nu) * (g0 + gradient*z)
    def residual(length):
        return (length/d)**3.5 * g(length/2) - ep
    if g0 < 0 or gradient < 0 or not (g0 or gradient):
        raise ValueError("Lateral interaction requires a positive, nondecreasing shear modulus profile")
    upper = d
    while residual(upper) < 0:
        upper *= 2
    lc = brentq(residual, 0., upper)
    gc = g(lc/2)
    rho = g(lc/4)/gc
    return lc, 0.2 * rho * (ep/gc)**(1/7) * d


def corrected(alpha):
    return alpha if alpha <= 1/3 else 1 - 2/math.sqrt(27*alpha)


def mutual(piles, systems, profile):
    """Build elastic off-diagonal flexibility once, before nonlinear updates."""
    h = systems[0].h
    width = 2*h
    elastic = [np.linalg.inv(s.head) for s in systems]
    critical_data = [critical(p,s.ei,*profile) for p,s in zip(piles,systems)]
    if any(p.length_m < lc for p,(lc,_) in zip(piles,critical_data)):
        warnings.warn("Pile shorter than PIGLET critical length. Lateral interaction is extrapolated.",
                      stacklevel=2)
    out = np.zeros((width*len(piles),)*2)
    powers = 1 + np.add.outer(np.arange(h), np.arange(h))
    for i,p in enumerate(piles):
        for j in range(i):
            q = piles[j]
            delta = np.array([p.x_m-q.x_m, p.y_m-q.y_m])
            spacing = np.linalg.norm(delta)
            along = np.outer(delta,delta)/spacing**2
            across = np.eye(2)-along
            alpha = math.sqrt(critical_data[i][1]*critical_data[j][1])/spacing
            # Eq 26 along the pair axis and normal to it. Eq 27 gives
            # second and third powers for cross terms and slope flexibility.
            factors = (np.kron(along,corrected(2*alpha)**powers)
                       + np.kron(across,corrected(alpha)**powers))
            ref = np.sign(elastic[i])*np.sqrt(abs(elastic[i]*elastic[j]))
            block = np.tile(ref,(2,2))*factors
            a,b = slice(i*width,(i+1)*width),slice(j*width,(j+1)*width)
            out[a,b], out[b,a] = block, block.T
    np.linalg.cholesky(out + block_diag(*(np.kron(np.eye(2),e) for e in elastic)))
    return out


def condense(systems, cross):
    """B d = local head motion + cross @ forces, forces = K @ local."""
    h = systems[0].h
    basis = np.vstack([s.maps.reshape(-1,6) for s in systems])
    stiffness = block_diag(*(np.kron(np.eye(2),s.head) for s in systems))
    local = np.linalg.solve(np.eye(len(cross))+cross@stiffness, basis)
    force = stiffness@local
    for s, transform in zip(systems,local.reshape(len(systems),2,h,6)):
        s.local_maps = transform
    return basis.T@force
