"""Calibrate the guidance gates against the recorded Apollo 11 callouts.

The P64 and P66 switch times, the PDI state and the burn time come straight
from the record. What is not public is the set of gate targets the guidance
aimed at, so those are fitted here so the simulated descent passes through
the altitudes, descent rates and forward speeds the crew called out.
"""

import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apollo.lm import FT, Gate, Mission, fly  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PDI_MET = 102 * 3600 + 33 * 60 + 5.01
BURN_S = 756.39  # SP-4029


def met_s(s: str) -> float:
    h, m, sec = (float(v) for v in s.split(":"))
    return h * 3600 + m * 60 + sec - PDI_MET


def load_callouts():
    rows = list(csv.DictReader(open(ROOT / "data" / "a11_descent_callouts.csv")))
    pts = []
    for r in rows:
        t = met_s(r["met"])
        for key, kind, scale in (("altitude_ft", "alt", FT), ("descent_rate_fps", "hdot", -FT), ("forward_fps", "vx", FT)):
            if r[key]:
                pts.append((t, kind, float(r[key]) * scale))
    return pts


POINTS = [p for p in load_callouts() if p[0] > 1.0]  # PDI itself is the initial state
NAMES = ["x0", "hg_x", "hg_z", "hg_vx", "hg_vz", "hg_ax", "hg_az", "lg_x", "lg_z", "lg_vx", "lg_vz", "p66_rate", "p66_tau"]
BASE = Mission()
X0 = np.array([BASE.x0, *(getattr(BASE.high_gate, k) for k in ("x", "z", "vx", "vz", "ax", "az")),
               *(getattr(BASE.low_gate, k) for k in ("x", "z", "vx", "vz")), BASE.p66_rate, BASE.p66_tau])
SCALE = np.array([20_000, 2_000, 500, 30, 10, 0.5, 0.3, 200, 50, 5, 2, 0.5, 2.0])


def mission(v) -> Mission:
    hg = Gate(v[1], v[2], v[3], v[4], v[5], v[6])
    lg = Gate(v[7], v[8], v[9], v[10], BASE.low_gate.ax, BASE.low_gate.az)
    return replace(BASE, x0=v[0], high_gate=hg, low_gate=lg, p66_rate=v[11], p66_tau=v[12])


@jax.jit
def trajectory(v):
    # Compiled once; the mission fields are traced values, not constants.
    return fly(mission(v), seconds=820.0)


def residuals(v):
    tr = np.asarray(trajectory(jnp.asarray(v)))
    t = tr[:, 6]
    res = []
    for tp, kind, val in POINTS:
        i = min(int(np.searchsorted(t, tp)), len(t) - 1)
        if kind == "alt":
            res.append((tr[i, 1] - val) / max(30.0, 0.05 * abs(val)))
        elif kind == "hdot":
            res.append((tr[i, 3] - val) / 1.0)
        else:
            res.append((tr[i, 2] - val) / 1.5)
    landed = np.argmax(tr[:, 1] <= 0.0) if np.any(tr[:, 1] <= 0.0) else len(tr) - 1
    res.append((t[landed] - BURN_S) / 5.0)
    res.append(tr[landed, 3] / 0.5 if tr[landed, 1] <= 0 else 50.0)  # land softly
    return np.array(res)


def loss(u):
    r = residuals(X0 + u * SCALE)
    return float(np.mean(r * r))


if __name__ == "__main__":
    print(f"{len(POINTS)} callout points; initial loss {loss(np.zeros(len(X0))):.2f}")
    best = minimize(loss, np.zeros(len(X0)), method="Nelder-Mead",
                    options={"maxiter": 3000, "xatol": 1e-3, "fatol": 1e-4, "adaptive": True})
    v = X0 + best.x * SCALE
    print(f"final loss {best.fun:.3f} after {best.nit} iterations")
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    (out / "calibrated.json").write_text(json.dumps({k: float(x) for k, x in zip(NAMES, v)}, indent=1))
    for k, x in zip(NAMES, v):
        print(f"  {k:9s} {x:12.2f}")
