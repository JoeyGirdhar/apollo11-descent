# Apollo 11 descent

Apollo 11's powered descent to the Moon, simulated on [Elodin](https://github.com/elodin-sys/elodin) and checked against what the crew actually called out on the way down.

![Eagle in the Elodin editor](docs/apollo_run.gif)

*Eagle (gold) from just before P64 to touchdown, next to the altitude Apollo 11 actually recorded (green, interpolated between callouts). Played back sped up.*

## Grounded in the record

* **The record.** `data/a11_descent_callouts.csv` holds 28 timestamped points: Aldrin's and Armstrong's altitude, descent rate and forward speed callouts from the [Apollo 11 Lunar Surface Journal](https://www.nasa.gov/wp-content/uploads/static/history/alsj/a11/a11.landing.html), plus the PDI state and burn time from NASA's SP-4029 tables. Every row cites its source (`data/SOURCES.md`).
* **The timeline.** P64 (102:41:32) and Armstrong's switch to P66 (102:43:22) set the phase changes directly.
* **The model.** A lunar module whose descent engine follows the real sequence: 10 % for the first 26 s, the fixed full-thrust point until guidance asks for less, then a one-way throttle-down into the 10 to 60 % band, mass flow from its specific impulse, lunar gravity and the curvature term over the roughly 500 km braking run (`apollo/lm.py`).
* **The guidance.** Each phase targets a gate the way the Apollo guidance did (Klumpp 1974): `a = a_T + 12 (r_T - r) / t^2 - 6 (v_T + v) / t`, with time-to-go counting down to the real gate times. P66 holds a descent rate and bleeds off forward speed.
* **Calibration.** The gate targets flown on Apollo 11 are not public in a usable form, so they are fitted to the 55 callout values (`scripts/calibrate.py`).

## Results

![Simulation vs the record](out/descent_vs_record.png)

* Touchdown at **754.2 s** after PDI, against **756.4 s** in the record.
* Median altitude error **22 ft** over 26 altitude callouts (worst about 3,500 ft, early in the braking phase).
* Descent rate follows the callouts through P64 and P66; contact at 0.81 m/s.
* Throttle-down is not fitted, and the sim predicts it at 350 s after PDI against 385 s in the record (102:39:30).
* The fitted PDI range comes out at 496 km.

Where it differs: in P66 the sim bleeds off forward speed faster than Armstrong did. He flew long by hand to clear a boulder field around West crater, which an automatic rate-of-descent mode does not do.

## Running it

Needs Python 3.13 and the dependencies in `pyproject.toml`.

```bash
python scripts/calibrate.py
python scripts/plot_vs_record.py
python -m pytest
python scripts/serve.py run 0.0.0.0:2240   # then: elodin editor 127.0.0.1:2240
```
