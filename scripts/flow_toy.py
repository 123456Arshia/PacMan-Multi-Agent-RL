"""Isolate the velocity grid on known return distributions without any RL or maps.

Take one hypothetical state and action, with a known capture probability and
fixed capture time. Solve for the grid by least squares using deterministic
quadrature. The 16 knot coefficients enter the velocity linearly, so this
bypasses network fitting, replay and bootstrapping. Results are illustrative.
"""
import csv
import sys

import torch

from flow_study.model import (BASE_SD, GAMMA, KNOTS, PARTICLES, STEPS,
                              integrate, velocity)

POTENTIAL = .25
CAPTURE = GAMMA ** 35  # hypothetical capture on step 36


def midpoint(count):
    return (torch.arange(count, dtype=torch.float64) + .5) / count


def fit(probability, sources=1024, times=64):
    if not 0 <= probability <= 1:
        raise ValueError("Probability must be in [0, 1]")
    x = BASE_SD * torch.special.ndtri(midpoint(sources))
    t, x = torch.meshgrid(midpoint(times), x, indexing="ij")
    x, t = x.flatten(), t.flatten()
    basis = torch.eye(2*KNOTS, dtype=x.dtype)
    design, response = [], []
    for y, w in ((-POTENTIAL, 1-probability), (CAPTURE-POTENTIAL, probability)):
        if w == 0:
            continue
        z = x + t*(y-x)
        a = velocity(basis, z.expand(len(basis), -1), t)
        design.append(a.T*w**.5)
        response.append((y-x)*w**.5)
    return torch.linalg.lstsq(torch.cat(design), torch.cat(response), driver="gelsd").solution


def experiment(probability, sources=1024, times=64):
    coef = fit(probability, sources, times)
    q = midpoint(PARTICLES)
    base = BASE_SD * torch.special.ndtri(q)
    truth = (q > 1-probability).double()*CAPTURE
    if abs(float(truth.mean()) - probability*CAPTURE) > 1e-12:
        raise ValueError("Probability must be exactly representable with 16 particles")
    for steps in (STEPS, 64):
        z = (integrate(coef, base, steps).sort().values + POTENTIAL)
        # Exact Wasserstein-1 to the two-point truth at these grid probabilities.
        yield dict(capture_probability=probability, steps=steps, true_mean=truth.mean().item(),
                   estimated_mean=z.mean().item(), wasserstein1=(z-truth).abs().mean().item(),
                   near_timeout=(z.abs() <= .05).sum().item(),
                   near_capture=((z-CAPTURE).abs() <= .05).sum().item(),
                   particles=PARTICLES)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [r for p in (0., .25, .5, .75, 1.) for r in experiment(p)]
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
