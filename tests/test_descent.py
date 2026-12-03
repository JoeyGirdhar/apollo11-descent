import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate import BURN_S, NAMES, POINTS, mission, trajectory  # noqa: E402

from apollo.lm import DPS_FTP_N, DPS_RATED_N, FT, fly  # noqa: E402

CAL = json.loads((ROOT / "out" / "calibrated.json").read_text())
V = np.array([CAL[k] for k in NAMES])


def landed(tr):
    i = int(np.argmax(tr[:, 1] <= 0.0))
    assert tr[i, 1] <= 0.0, "never reached the surface"
    return i


def test_lands_softly_on_the_real_timeline():
    tr = np.asarray(trajectory(jnp.asarray(V)))
    i = landed(tr)
    assert abs(tr[i, 6] - BURN_S) < 10.0
    assert -tr[i, 3] < 1.5  # m/s down at contact
    assert abs(tr[i, 2]) < 1.0  # m/s forward at contact
    assert tr[i, 4] > 0.0


def test_follows_the_altitude_callouts():
    tr = np.asarray(trajectory(jnp.asarray(V)))
    tr = tr[: landed(tr) + 1]
    errs = [abs(np.interp(t, tr[:, 6], tr[:, 1]) - z) / FT for t, kind, z in POINTS if kind == "alt"]
    assert np.median(errs) < 100.0


def test_no_full_thrust_after_braking():
    tr = np.asarray(trajectory(jnp.asarray(V)))
    after = tr[(tr[:, 5] > 0.5) & (tr[:, 1] > 0.0)]
    assert np.all(after[:, 7] <= 0.6 * DPS_RATED_N + 1e-6)
    assert np.all(after[:, 7] < DPS_FTP_N)


def test_elodin_world_flies_the_calibrated_trajectory():
    from apollo.sim import build

    ms = mission(V)
    start_s, run_s = 470.0, 20.0
    ref = np.asarray(fly(ms, seconds=start_s + run_s))
    i0 = int(round(start_s / ms.dt)) - 1
    rec_t, rec_z = np.array([0.0, 800.0]), np.array([1000.0, 1.0])
    world, system, rate = build(ms, ref[i0], rec_t, rec_z)
    ex = world.build(system, simulation_rate=rate)
    ex.run(int(run_s * rate), show_progress=False)
    df = ex.history(["eagle.lm_state"])
    states = np.stack([np.asarray(r.to_numpy()) for r in df["eagle.lm_state"]])
    last = states[-1]
    match = ref[int(np.argmin(np.abs(ref[:, 6] - last[6])))]
    assert np.allclose(last[:2], match[:2], atol=1.0)
