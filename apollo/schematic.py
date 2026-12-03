"""Editor layout: chase view of Eagle plus the record comparison."""

from elodin import ui

GOLD = ui.color(230, 190, 70)
GREEN = ui.color(80, 220, 110, 170)
CLEAR = ui.color(0, 0, 0, 0)


def build() -> ui.Schematic:
    return ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="Eagle",
                fov=50.0,
                active=True,
                show_grid=True,
                show_arrows=False,
                pos="eagle.world_pos.translate_world(-160, -220, 70)",
                look_at="eagle.world_pos",
                up="(0, 0, 1)",
                smoothing=0.6,
                share=0.66,
            ),
            ui.vsplit(
                ui.graph("eagle.altitude_ft[0], record.altitude_ft[0]", name="Altitude: sim vs Apollo 11 record (ft)", colors=["yellow", "green"]),
                ui.graph("eagle.descent_rate_fps[0]", name="Descent rate (ft/s)", colors=["yellow"]),
                ui.graph("eagle.forward_speed_fps[0]", name="Forward speed (ft/s)", colors=["yellow"]),
                ui.graph("eagle.thrust_pct[0], eagle.program[0]", name="Throttle (%) and program", colors=["orange", "white"]),
                share=0.34,
            ),
        ),
        ui.object_3d("eagle.world_pos", mesh=ui.box(x=9.0, y=9.0, z=7.0, color=GOLD)),
        ui.object_3d("record.world_pos", mesh=ui.sphere(radius=5.0, color=GREEN)),
        ui.object_3d("site.world_pos", mesh=ui.sphere(radius=4.0, color=ui.color(255, 255, 255), emissivity=2.0)),
        ui.line_3d("eagle.world_pos", line_width=2.5, color=GOLD, perspective=False, future_color=CLEAR),
        ui.line_3d("record.world_pos", line_width=2.0, color=GREEN, perspective=False, future_color=CLEAR),
    )
