"""Tests for procedural non-grid 3D complex layouts (rounded, cavern, joined, vertical, hybrid)."""

from __future__ import annotations

import json

import pytest

from fieldaudit import EnvConfig, FieldAuditEnv
from fieldaudit.schemas import COMPLEX_LAYOUT_STYLES
from fieldaudit.world import generate_world, verify_solvability


@pytest.mark.parametrize("style", COMPLEX_LAYOUT_STYLES)
def test_complex_layout_generation_solvability_and_determinism(style: str) -> None:
    cfg = EnvConfig(layout_style=style, facility_size=10, traffic_density=0.0)
    w1 = generate_world(seed=100, config=cfg)
    w2 = generate_world(seed=100, config=cfg)
    assert w1.layout_style == style
    assert verify_solvability(w1)
    assert len(w1.rooms) == 10
    assert len(w1.walls) > 40
    assert any(abs(w.yaw) > 0.05 for w in w1.walls) or style == "vertical_mezzanine"
    assert [(r.room_id, r.center_x, r.center_y, r.elevation_z) for r in w1.rooms] == [
        (r.room_id, r.center_x, r.center_y, r.elevation_z) for r in w2.rooms
    ]


def test_random_layout_style_produces_multiple_archetypes() -> None:
    seen = set()
    for seed in range(20, 44):
        w = generate_world(seed=seed, config=EnvConfig(layout_style="random", facility_size=8))
        assert w.layout_style in COMPLEX_LAYOUT_STYLES
        assert verify_solvability(w)
        seen.add(w.layout_style)
    assert len(seen) >= 4


def test_rover_climbs_3d_mezzanine_ramp_without_wall_hits() -> None:
    cfg = EnvConfig(layout_style="vertical_mezzanine", facility_size=10, traffic_density=0.0, battery=150.0)
    env = FieldAuditEnv(config=cfg)
    obs, _ = env.reset(seed=45)
    assert env.world is not None and env.controller is not None
    assert env.world.room_map["R3"].elevation_z > 0.4

    obs, _, _, _, _ = env.step(json.dumps({"tool": "navigate_to", "room": "R3"}))
    assert obs.last_tool_result.get("status") == "arrived"
    assert obs.pose.room_id == "R3"
    assert obs.bumper_collisions == 0
    z = float(env.data.xpos[env.controller._chassis_body_id][2])
    assert z >= 0.55
    env.close()


@pytest.mark.parametrize("style", COMPLEX_LAYOUT_STYLES)
def test_npcs_stay_inside_walls_and_bounds_on_complex_layouts(style: str) -> None:
    from fieldaudit.sim.npcs import DynamicEntityManager

    w = generate_world(seed=44, config=EnvConfig(layout_style=style, facility_size=10, traffic_density=0.8))
    mgr = DynamicEntityManager(w)
    min_x, max_x, min_y, max_y = w.bounds
    import math

    def _clears_walls(x: float, y: float, margin: float = 0.14) -> bool:
        for wall in w.walls:
            dx, dy = x - wall.x, y - wall.y
            c, s = math.cos(-wall.yaw), math.sin(-wall.yaw)
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            if abs(lx) < wall.half_x + margin and abs(ly) < wall.half_y + margin:
                return False
        return True

    for step in range(400):
        rx, ry = (mgr.agv.x + 0.6, mgr.agv.y + 0.4) if step % 80 < 15 else (w.spawn_x, w.spawn_y)
        mgr.step(0.1, rx, ry)
        for ent in mgr.entities:
            assert min_x <= ent.x <= max_x and min_y <= ent.y <= max_y, f"{style}: {ent.entity_id} OOB"
            assert _clears_walls(ent.x, ent.y, margin=0.14), f"{style}: {ent.entity_id} hit wall at ({ent.x:.2f},{ent.y:.2f})"
