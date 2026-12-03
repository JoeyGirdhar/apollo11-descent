"""Serve the calibrated descent to the Elodin editor, starting before P64.

    python scripts/serve.py run 0.0.0.0:2240
"""

import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import NAMES, POINTS, mission  # noqa: E402

from apollo.lm import fly  # noqa: E402
from apollo.schematic import build as build_schematic  # noqa: E402
from apollo.sim import build  # noqa: E402

START_S = 470.0  # about 40 s before P64

ROOT = Path(__file__).resolve().parents[1]
cal = json.loads((ROOT / "out" / "calibrated.json").read_text())
ms = mission(np.array([cal[k] for k in NAMES]))
tr = np.asarray(fly(ms, seconds=START_S))
start = tr[-1]
alt_pts = sorted((t, z) for t, kind, z in POINTS if kind == "alt")
rec_t = np.array([0.0] + [t for t, _ in alt_pts])
rec_z = np.array([float(ms.z0)] + [z for _, z in alt_pts])

world, system, rate = build(ms, start, rec_t, rec_z)
world.schematic(build_schematic(), "apollo11.kdl")
world.run(system, simulation_rate=rate, max_ticks=int((790.0 - START_S) * rate), generate_real_time=True)
