"""Apollo 11 lunar module powered descent: dynamics and guidance.

Frame: x downrange toward the landing site (site at x = 0, so x < 0 before
it), z altitude above the site, metres and seconds. The braking phase covers
hundreds of kilometres of curved surface, so the vertical acceleration
carries the centrifugal term v_x^2 / (R + z) of a flat-moon approximation.

Guidance follows the structure of the Apollo lunar descent guidance (Klumpp,
"Apollo Lunar Descent Guidance", Automatica 1974): each phase targets a
position, velocity and acceleration at its gate and commands

    a = a_T + 12 (r_T - r) / t^2 - 6 (v_T + v) / t

Klumpp takes the time-to-go from a jerk condition on the gate targets. The
targets flown on Apollo 11 are not published in a usable form, but the
timeline is: P64 began at 102:41:32 (507 s after PDI) and Armstrong took
over in P66 at 102:43:22 (617 s). So here each phase's time-to-go counts
down to its real gate time, and the gate states are calibrated against the
recorded callouts (scripts/calibrate.py).

P63 (braking) aims at high gate, P64 (approach) at low gate, and P66 holds a
descent rate while nulling forward speed. The descent engine runs at its
fixed full-thrust point in P63 until guidance asks for less than 60 %, then
throttles between 10 % and 60 %, as on the real DPS.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

G_MOON = 1.62
R_MOON = 1_737_400.0
G0 = 9.80665
FT = 0.3048

# Descent propulsion system, nominal public figures.
DPS_RATED_N = 46_700.0  # 10,500 lbf
DPS_FTP_N = 43_900.0  # fixed full-thrust point, about 9,870 lbf
DPS_ISP_S = 305.0
PDI_TRIM_S = 26.0  # 10 % throttle at ignition before throttle-up


@dataclass(frozen=True)
class Gate:
    x: float  # m, downrange of the site (negative = before it)
    z: float  # m
    vx: float
    vz: float
    ax: float
    az: float


@dataclass(frozen=True)
class Mission:
    x0: float = -470_000.0  # downrange of the site at PDI
    z0: float = 6.4 * 1852.0  # SP-4029: 6.4 nmi
    vx0: float = 5_564.9 * FT  # SP-4029, space-fixed (lunar rotation is ~4.6 m/s)
    vz0: float = 0.0
    m0: float = 15_100.0  # kg at PDI
    high_gate: Gate = field(default_factory=lambda: Gate(-8_000.0, 2_300.0, 150.0, -45.0, -1.5, 0.2))
    low_gate: Gate = field(default_factory=lambda: Gate(-200.0, 150.0, 18.0, -5.0, -0.4, 0.0))
    t_high_gate: float = 507.0  # s after PDI, P64 at 102:41:32
    t_low_gate: float = 617.0  # s after PDI, P66 at 102:43:22
    p66_rate: float = -1.0  # m/s, held descent rate in P66
    p66_tau: float = 4.0  # s, how quickly P66 bleeds off forward speed
    dt: float = 0.1


def _gate_accel(g: Gate, x, z, vx, vz, t):
    ax = g.ax + 12 * (g.x - x) / t**2 - 6 * (g.vx + vx) / t
    az = g.az + 12 * (g.z - z) / t**2 - 6 * (g.vz + vz) / t
    return ax, az


def step(state, ms: Mission):
    """state = [x, z, vx, vz, m, phase, t, thrust_N, pitch_rad], t from PDI."""
    x, z, vx, vz, m, phase, t, _, _ = state
    g_eff = G_MOON - vx * vx / (R_MOON + z)

    phase = jnp.where(t < ms.t_high_gate, 0.0, jnp.where(t < ms.t_low_gate, 1.0, 2.0))
    t63 = jnp.maximum(ms.t_high_gate - t, 2.0)
    t64 = jnp.maximum(ms.t_low_gate - t, 2.0)
    ax63, az63 = _gate_accel(ms.high_gate, x, z, vx, vz, t63)
    ax64, az64 = _gate_accel(ms.low_gate, x, z, vx, vz, t64)
    ax66 = -vx / ms.p66_tau
    az66 = (ms.p66_rate - vz) / 1.5
    ax = jnp.select([phase < 0.5, phase < 1.5], [ax63, ax64], ax66)
    az = jnp.select([phase < 0.5, phase < 1.5], [az63, az64], az66)

    # Thrust acceleration = commanded kinematic acceleration + gravity.
    tx, tz = ax, az + g_eff
    want = m * jnp.sqrt(tx * tx + tz * tz)
    # The fixed full-thrust point is a braking-phase setting. After throttle
    # down the engine stays in its 10-60 % band, so P64/P66 saturate at 60 %
    # instead of jumping back up to full thrust.
    # Throttle-down is one-way: once the engine leaves the full-thrust point
    # (last step's thrust below it) it never goes back, as on Apollo 11
    # (throttle down at 102:39:30).
    # PDI opens at 10 % for 26 s while the engine gimbal trims, then goes to
    # full thrust and stays there until guidance asks for less than 60 %.
    band = jnp.clip(want, 0.1 * DPS_RATED_N, 0.6 * DPS_RATED_N)
    still_full = state[7] >= DPS_FTP_N - 1.0
    full = (phase < 0.5) & ((t < PDI_TRIM_S + 1.0) | (still_full & (want > 0.6 * DPS_RATED_N)))
    thrust = jnp.where(t < PDI_TRIM_S, 0.1 * DPS_RATED_N, jnp.where(full, DPS_FTP_N, band))
    ux, uz = tx / jnp.maximum(jnp.sqrt(tx * tx + tz * tz), 1e-6), tz / jnp.maximum(jnp.sqrt(tx * tx + tz * tz), 1e-6)
    uz = jnp.maximum(uz, 0.02)  # never point the engine below the horizon

    dt = ms.dt
    on = z > 0.0
    ax_real = thrust * ux / m
    az_real = thrust * uz / m - g_eff
    vx = jnp.where(on, vx + ax_real * dt, vx)
    vz = jnp.where(on, vz + az_real * dt, vz)
    x = jnp.where(on, x + vx * dt, x)
    z = jnp.where(on, z + vz * dt, z)
    m = jnp.where(on, m - thrust / (DPS_ISP_S * G0) * dt, m)
    pitch = jnp.arctan2(ux, uz)
    return jnp.array([x, z, vx, vz, m, phase, t + dt, thrust, pitch])


def initial_state(ms: Mission):
    return jnp.array([ms.x0, ms.z0, ms.vx0, ms.vz0, ms.m0, 0.0, 0.0, DPS_FTP_N, 0.0])


def fly(ms: Mission, seconds: float = 800.0):
    n = int(seconds / ms.dt)

    def body(s, _):
        s2 = step(s, ms)
        return s2, s2

    _, traj = jax.lax.scan(body, initial_state(ms), None, length=n)
    return traj
