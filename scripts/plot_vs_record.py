"""Plot the calibrated descent against the recorded Apollo 11 callouts."""

import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import NAMES, POINTS, mission, trajectory  # noqa: E402

from apollo.lm import FT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
cal = json.loads((ROOT / "out" / "calibrated.json").read_text())
v = jnp.array([cal[k] for k in NAMES])
tr = np.asarray(trajectory(v))
ms = mission(np.array([cal[k] for k in NAMES]))
t = tr[:, 6]
land = int(np.argmax(tr[:, 1] <= 0.0)) if np.any(tr[:, 1] <= 0.0) else len(tr) - 1
tr, t = tr[: land + 1], t[: land + 1]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
SIM, REC = "#2f6fdb", "#d9822b"
panels = [
    ("alt", "altitude (ft)", tr[:, 1] / FT, True),
    ("hdot", "descent rate (ft/s)", -tr[:, 3] / FT, False),
    ("vx", "forward speed (ft/s)", tr[:, 2] / FT, True),
]
for ax, (kind, label, sim, log) in zip(axes, panels):
    ax.plot(t, sim, color=SIM, lw=2, label="simulation")
    pts = [(tp, val) for tp, k, val in POINTS if k == kind]
    if pts:
        tp, val = zip(*pts)
        val = np.array(val) / FT if kind != "hdot" else -np.array(val) / FT
        ax.scatter(tp, val, color=REC, s=28, zorder=3, label="Apollo 11 record")
    for tt, name in ((float(ms.t_high_gate), "P64"), (float(ms.t_low_gate), "P66")):
        ax.axvline(tt, color="#999", lw=0.8, ls="--")
        ax.text(tt + 4, ax.get_ylim()[1] * (0.6 if log else 0.9), name, color="#777", fontsize=9)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("seconds after powered descent initiation")
    ax.set_ylabel(label)
axes[0].set_ylim(10, 6e4)
axes[2].set_ylim(1, 8e3)
axes[0].legend(frameon=False, loc="lower left")
axes[1].set_xlim(450, t[-1] + 10)
axes[1].set_ylim(0, 160)
fig.suptitle(f"Apollo 11 powered descent: simulation vs the recorded callouts (touchdown at {t[-1]:.0f} s, real 756 s)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
out = ROOT / "out" / "descent_vs_record.png"
fig.savefig(out, dpi=160)

alt = [(tp, val) for tp, k, val in POINTS if k == "alt"]
err = [abs(np.interp(tp, t, tr[:, 1]) - val) / FT for tp, val in alt]
print(f"altitude callouts: median error {np.median(err):.0f} ft, worst {max(err):.0f} ft over {len(err)} points")
print(f"touchdown at {t[-1]:.1f} s, vertical {-tr[-1, 3]:.2f} m/s, forward {tr[-1, 2]:.2f} m/s, "
      f"propellant used {tr[0, 4] - tr[-1, 4]:.0f} kg")
print("saved", out)
