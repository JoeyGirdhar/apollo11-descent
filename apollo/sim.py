"""The calibrated Apollo 11 descent running inside Elodin.

The lunar module is advanced by the same `step` used for calibration (so the
editor shows exactly the calibrated trajectory), and a second marker rides
alongside at the altitude the crew actually called out, interpolated
between callouts.

Frame for display: x downrange (site at 0), y crossrange, z up. The grid at
z = 0 stands in for the lunar surface.

NOTE: no `from __future__ import annotations`; @el.map reads the annotations.
"""

import typing as ty

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

from .lm import FT, Mission, step


def vec(name: str, n: int) -> ty.Any:
    return ty.Annotated[jax.Array, el.Component(name, el.ComponentType(el.PrimitiveType.F64, (n,)))]


LmState = vec("lm_state", 9)
Altitude = vec("altitude_ft", 1)
DescentRate = vec("descent_rate_fps", 1)
ForwardSpeed = vec("forward_speed_fps", 1)
Throttle = vec("thrust_pct", 1)
Phase = vec("program", 1)  # 63, 64 or 66
RecordMarker = vec("record_marker", 1)


def build(ms: Mission, start_state: np.ndarray, record_t: np.ndarray, record_alt_m: np.ndarray):
    rate = 1.0 / ms.dt
    rec_t = jnp.asarray(record_t)
    rec_z = jnp.asarray(np.log(np.maximum(record_alt_m, 1.0)))  # interpolate in log altitude
    start_t = float(start_state[6])

    @el.system
    def descent(
        tick: el.Query[el.SimulationTick],
        q: el.Query[LmState, el.WorldPos],
    ) -> el.Query[LmState, el.WorldPos, Altitude, DescentRate, ForwardSpeed, Throttle, Phase]:
        def update(s, _pos):
            s = step(s, ms)
            x, z, vx, vz, _m, phase, _t, thrust, pitch = (s[i] for i in range(9))
            half = -0.5 * pitch  # lean back against the direction of travel while braking
            quat = jnp.array([0.0, jnp.sin(half), 0.0, jnp.cos(half)])
            pose = el.SpatialTransform(angular=el.Quaternion(quat), linear=jnp.array([x, 0.0, jnp.maximum(z, 0.0)]))
            return (
                s,
                pose,
                jnp.array([z / FT]),
                jnp.array([-vz / FT]),
                jnp.array([vx / FT]),
                jnp.array([100.0 * thrust / 46_700.0]),
                jnp.array([jnp.select([phase < 0.5, phase < 1.5], [63.0, 64.0], 66.0)]),
            )

        return q.map((LmState, el.WorldPos, Altitude, DescentRate, ForwardSpeed, Throttle, Phase), update)

    @el.system
    def record(
        tick: el.Query[el.SimulationTick],
        lm: el.Query[LmState],
        q: el.Query[RecordMarker, el.WorldPos, Altitude],
    ) -> el.Query[el.WorldPos, Altitude]:
        t = start_t + tick[0] / rate
        x_lm = jnp.asarray(lm[0]).reshape(-1)[0]

        def update(_m, _p, _a):
            # Ride 40 m to the side of the lunar module, at the recorded altitude.
            alt = jnp.exp(jnp.interp(t, rec_t, rec_z))
            return el.SpatialTransform(linear=jnp.array([x_lm, 40.0, alt])), jnp.array([alt / FT])

        return q.map((el.WorldPos, Altitude), update)

    world = el.World()
    s0 = jnp.asarray(start_state)
    world.spawn(
        [
            el.Body(world_pos=el.SpatialTransform(linear=jnp.array([float(s0[0]), 0.0, float(s0[1])]))),
            el.C(LmState, s0),
            el.C(Altitude, jnp.array([float(s0[1]) / FT])),
            el.C(DescentRate, jnp.array([0.0])),
            el.C(ForwardSpeed, jnp.array([0.0])),
            el.C(Throttle, jnp.array([0.0])),
            el.C(Phase, jnp.array([63.0])),
        ],
        name="eagle",
    )
    world.spawn(
        [
            el.Body(world_pos=el.SpatialTransform(linear=jnp.array([float(s0[0]), 40.0, float(s0[1])]))),
            el.C(RecordMarker, jnp.array([1.0])),
            el.C(Altitude, jnp.array([float(s0[1]) / FT])),
        ],
        name="record",
    )
    # Tranquility Base, the target the guidance flies to.
    world.spawn([el.Body(world_pos=el.SpatialTransform(linear=jnp.zeros(3)))], name="site")
    return world, descent | record, rate
