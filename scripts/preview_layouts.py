"""Render a 3D MuJoCo visual gallery of all non-grid complex layouts and run a physical rover drive test."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from PIL import Image, ImageDraw

from fieldaudit import EnvConfig, FieldAuditEnv, configure_logging
from fieldaudit.schemas import COMPLEX_LAYOUT_STYLES


def render_style_frame(
    style: str,
    seed: int,
    *,
    facility_size: int = 10,
    width: int = 800,
    height: int = 500,
    elevation: float = -48.0,
    azimuth: float = 115.0,
) -> tuple[Image.Image, dict[str, object]]:
    cfg = EnvConfig(
        layout_style=style,  # type: ignore[arg-type]
        facility_size=facility_size,
        battery=180.0,
        traffic_density=0.0,
        debug_markers=False,
        max_steps=60,
    )
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=seed)
    assert env.model is not None and env.data is not None and env.world is not None

    rend = mujoco.Renderer(env.model, height=height, width=width)
    rend._scene_option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    cam = mujoco.MjvCamera()
    min_x, max_x, min_y, max_y = env.world.bounds
    span = max(max_x - min_x, max_y - min_y)
    cam.lookat[:] = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.35]
    cam.distance = max(16.0, span * 1.28)
    cam.azimuth = azimuth
    cam.elevation = elevation
    rend.update_scene(env.data, camera=cam)
    img = Image.fromarray(rend.render())
    rend.close()

    # Physical drive test: pick up to 3 target rooms (including highest-elevation room!)
    rooms = list(env.world.rooms)
    highest = max(rooms, key=lambda r: r.elevation_z)
    targets = []
    for cand in (rooms[1], rooms[min(3, len(rooms) - 1)], highest):
        if cand.room_id != "R0" and cand.room_id not in targets:
            targets.append(cand.room_id)

    arrived = 0
    max_z = 0.0
    wall_hits = 0
    hops_log: list[str] = []
    for tgt in targets:
        obs, _, _, _, _ = env.step(json.dumps({"tool": "navigate_to", "room": tgt}))
        res = obs.last_tool_result or {}
        st = res.get("status", "?")
        cur_z = float(env.data.xpos[env.controller._chassis_body_id][2]) if env.controller is not None else 0.0
        max_z = max(max_z, cur_z)
        wall_hits = obs.bumper_collisions
        if st == "arrived":
            arrived += 1
        hops_log.append(f"{tgt}:{st}(z={cur_z:.2f})")

    stats = {
        "style": style,
        "rooms": len(rooms),
        "walls": len(env.world.walls),
        "surfaces": len(env.world.floor_surfaces),
        "pillars": sum(1 for o in env.world.static_obstacles if o.shape == "cylinder"),
        "max_room_z": max(r.elevation_z for r in rooms),
        "rover_max_z": round(max_z, 2),
        "arrived": f"{arrived}/{len(targets)}",
        "wall_hits": wall_hits,
        "hops": ", ".join(hops_log),
    }
    env.close()
    return img, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 3D gallery and run MuJoCo drive check on all complex layout styles.")
    parser.add_argument("--out", default="docs/assets/complex_layouts_gallery.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=10)
    args = parser.parse_args()

    configure_logging("WARNING")
    w, h = 720, 440
    cols, rows = 3, 2
    header_h = 34
    canvas = Image.new("RGB", (cols * w, rows * (h + header_h)), (14, 18, 22))
    draw = ImageDraw.Draw(canvas)

    angles = {
        "rounded_rotunda": (-54.0, 105.0),
        "cavern_tunnels": (-56.0, 95.0),
        "joined_atrium": (-50.0, 120.0),
        "vertical_mezzanine": (-30.0, 132.0),
        "vertical_shaft": (-48.0, 145.0),
        "hybrid_complex": (-34.0, 128.0),
    }

    for idx, style in enumerate(COMPLEX_LAYOUT_STYLES):
        el, az = angles.get(style, (-48.0, 115.0))
        img, st = render_style_frame(style, args.seed + idx, facility_size=args.size, width=w, height=h, elevation=el, azimuth=az)
        print(
            f"{style:20s} | rooms={st['rooms']:2d} walls={st['walls']:3d} ramps/decks={st['surfaces']:2d} "
            f"pillars={st['pillars']:2d} maxZ={st['max_room_z']:.2f}m roverZ={st['rover_max_z']:.2f}m "
            f"hops={st['arrived']} wall_hits={st['wall_hits']} | {st['hops']}"
        )
        c = idx % cols
        r = idx // cols
        x0 = c * w
        y0 = r * (h + header_h)
        draw.rectangle([x0, y0, x0 + w, y0 + header_h], fill=(22, 27, 33))
        label = f"  {style.upper()}  |  {st['rooms']} rooms · {st['walls']} walls · maxZ={st['max_room_z']:.2f}m · drive {st['arrived']}"
        draw.text((x0 + 8, y0 + 9), label, fill=(192, 250, 114))
        canvas.paste(img, (x0, y0 + header_h))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved gallery -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
