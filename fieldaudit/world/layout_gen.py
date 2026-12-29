"""Procedural non-grid 3D facility layout generator (rounded, cavern, joined, vertical, hybrid)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np

from fieldaudit.schemas import COMPLEX_LAYOUT_STYLES, EnvConfig
from fieldaudit.world.types import Doorway, FloorSurface, Room, StaticObstacle, WallSegment

ComplexStyle = Literal[
    "random",
    "rounded_rotunda",
    "cavern_tunnels",
    "joined_atrium",
    "vertical_mezzanine",
    "vertical_shaft",
    "hybrid_complex",
]

_CHAMBER_NAMES = [
    "Entry Rotunda & Charging Vestibule",
    "South Process Silo",
    "Transit Spine West",
    "Central Transit Atrium",
    "Transit Spine East",
    "North Transfer Gallery",
    "Utility Manifold & Switchgear Hall",
    "East Isolation Vault",
    "Upper Mezzanine Control Deck",
    "Deep Cavern Chiller Chamber",
    "North Exhaust Gallery",
    "Compressor Rotunda",
    "Filtration Annex",
    "Far-East Switchgear Alcove",
    "Upper Observation Terrace",
    "Auxiliary Maintenance Pod",
]

_WALL_PALETTES: dict[str, tuple[float, float, float, float]] = {
    "rounded_rotunda": (0.46, 0.53, 0.62, 1.0),
    "cavern_tunnels": (0.36, 0.34, 0.32, 1.0),
    "joined_atrium": (0.52, 0.55, 0.59, 1.0),
    "vertical_mezzanine": (0.44, 0.50, 0.58, 1.0),
    "vertical_shaft": (0.48, 0.51, 0.56, 1.0),
    "hybrid_complex": (0.45, 0.48, 0.54, 1.0),
}

_FLOOR_PALETTES: dict[str, tuple[float, float, float, float]] = {
    "rounded_rotunda": (0.24, 0.30, 0.36, 1.0),
    "cavern_tunnels": (0.22, 0.20, 0.19, 1.0),
    "joined_atrium": (0.28, 0.31, 0.35, 1.0),
    "vertical_mezzanine": (0.26, 0.34, 0.42, 1.0),
    "vertical_shaft": (0.26, 0.29, 0.34, 1.0),
    "hybrid_complex": (0.27, 0.31, 0.36, 1.0),
}


@dataclass(frozen=True)
class _ChamberSpec:
    room_id: str
    cx: float
    cy: float
    radius: float
    elevation_z: float
    shape: Literal["rect", "round", "cave", "joined", "terrace"]
    polygon: tuple[tuple[float, float], ...]
    wall_height: float
    is_agv_lane: bool = False
    zone_hint: str = ""
    wall_rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class _EdgeSpec:
    u: str
    v: str
    width: float = 1.65
    curved_offset: float = 0.0
    joined: bool = False
    is_ramp: bool = False


@dataclass(frozen=True)
class GeneratedLayout:
    style: str
    rooms: tuple[Room, ...]
    doorways: tuple[Doorway, ...]
    walls: tuple[WallSegment, ...]
    floor_surfaces: tuple[FloorSurface, ...]
    pillars: tuple[StaticObstacle, ...]
    agv_ids: tuple[str, ...]
    bounds: tuple[float, float, float, float]
    graph: nx.Graph
    edge_centerlines: dict[tuple[str, str], tuple[tuple[float, float], ...]] = None  # type: ignore[assignment]


def _regular_polygon(cx: float, cy: float, radius: float, sides: int, phase: float = 0.0) -> tuple[tuple[float, float], ...]:
    pts = []
    for k in range(sides):
        ang = phase + (2.0 * math.pi * k) / sides
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return tuple(pts)


def _cave_polygon(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    base_r: float,
    sides: int = 14,
    roughness: float = 0.18,
) -> tuple[tuple[float, float], ...]:
    p1 = float(rng.uniform(0.0, 2.0 * math.pi))
    p2 = float(rng.uniform(0.0, 2.0 * math.pi))
    p3 = float(rng.uniform(0.0, 2.0 * math.pi))
    a1 = float(rng.uniform(0.06, roughness))
    a2 = float(rng.uniform(0.04, roughness * 0.75))
    a3 = float(rng.uniform(0.02, roughness * 0.45))
    pts = []
    for k in range(sides):
        ang = (2.0 * math.pi * k) / sides
        mod = 1.0 + a1 * math.sin(2.0 * ang + p1) + a2 * math.cos(3.0 * ang + p2) + a3 * math.sin(5.0 * ang + p3)
        r = max(base_r * 0.78, min(base_r * 1.24, base_r * mod))
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return tuple(pts)


def _rect_polygon(cx: float, cy: float, hx: float, hy: float, yaw: float = 0.0, chamfer: float = 0.0) -> tuple[tuple[float, float], ...]:
    if chamfer > 0.05:
        c = min(chamfer, hx * 0.45, hy * 0.45)
        local = [
            (hx - c, -hy),
            (hx, -hy + c),
            (hx, hy - c),
            (hx - c, hy),
            (-hx + c, hy),
            (-hx, hy - c),
            (-hx, -hy + c),
            (-hx + c, -hy),
        ]
    else:
        local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    return tuple((cx + lx * cyaw - ly * syaw, cy + lx * syaw + ly * cyaw) for lx, ly in local)


def _ray_polygon_hit(
    cx: float,
    cy: float,
    ux: float,
    uy: float,
    poly: tuple[tuple[float, float], ...],
) -> tuple[float, float, float]:
    """Return (hit_x, hit_y, dist) where ray (cx, cy) + t*(ux, uy) exits closed polygon."""
    best_t = float("inf")
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        denom = ux * ey - uy * ex
        if abs(denom) < 1e-9:
            continue
        dx, dy = ax - cx, ay - cy
        t = (dx * ey - dy * ex) / denom
        s = (dx * uy - dy * ux) / denom
        if t > 1e-4 and -1e-4 <= s <= 1.0001 and t < best_t:
            best_t = t
    if not math.isfinite(best_t):
        best_t = 1.8
    return cx + best_t * ux, cy + best_t * uy, best_t


def _clip_segment_against_portal(
    p1: tuple[float, float],
    p2: tuple[float, float],
    portal_xy: tuple[float, float],
    portal_dir: tuple[float, float],
    portal_half_w: float,
    portal_depth: float = 0.85,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Remove the portion of wall segment (p1, p2) inside the portal cutout box."""
    px, py = portal_xy
    ux, uy = portal_dir
    nx, ny = -uy, ux

    def to_local(pt: tuple[float, float]) -> tuple[float, float]:
        rx, ry = pt[0] - px, pt[1] - py
        return rx * ux + ry * uy, rx * nx + ry * ny

    u1, v1 = to_local(p1)
    u2, v2 = to_local(p2)

    t0, t1 = 0.0, 1.0
    du, dv = u2 - u1, v2 - v1
    for p_val, q_val in (
        (-du, u1 + portal_depth),
        (du, portal_depth - u1),
        (-dv, v1 + portal_half_w),
        (dv, portal_half_w - v1),
    ):
        if abs(p_val) < 1e-9:
            if q_val < 0.0:
                return [(p1, p2)]
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return [(p1, p2)]
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return [(p1, p2)]
                if r < t1:
                    t1 = r

    if t1 <= t0 + 1e-5:
        return [(p1, p2)]

    out: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if t0 > 0.02:
        q = (p1[0] + t0 * (p2[0] - p1[0]), p1[1] + t0 * (p2[1] - p1[1]))
        if math.hypot(q[0] - p1[0], q[1] - p1[1]) > 0.10:
            out.append((p1, q))
    if t1 < 0.98:
        q = (p1[0] + t1 * (p2[0] - p1[0]), p1[1] + t1 * (p2[1] - p1[1]))
        if math.hypot(p2[0] - q[0], p2[1] - q[1]) > 0.10:
            out.append((q, p2))
    return out


def _point_to_seg_dist(px: float, py: float, a: tuple[float, float], b: tuple[float, float]) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < 1e-9:
        return math.hypot(px - a[0], py - a[1])
    t = max(0.0, min(1.0, ((px - a[0]) * vx + (py - a[1]) * vy) / l2))
    return math.hypot(px - (a[0] + t * vx), py - (a[1] + t * vy))


def _make_wall_segment(
    name: str,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    height: float,
    thickness: float,
    z_base: float = 0.0,
    rgba: tuple[float, float, float, float] | None = None,
    overlap: float = 0.04,
) -> WallSegment | None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 0.08:
        return None
    yaw = math.atan2(dy, dx)
    return WallSegment(
        name=name,
        x=0.5 * (p1[0] + p2[0]),
        y=0.5 * (p1[1] + p2[1]),
        half_x=0.5 * length + overlap,
        half_y=0.5 * thickness,
        height=height,
        yaw=yaw,
        z_base=z_base,
        rgba=rgba,
    )


def _sample_bezier(
    p0: tuple[float, float],
    pc: tuple[float, float],
    p1: tuple[float, float],
    n_seg: int,
) -> list[tuple[float, float]]:
    pts = []
    for k in range(n_seg + 1):
        t = k / n_seg
        omt = 1.0 - t
        x = omt * omt * p0[0] + 2.0 * omt * t * pc[0] + t * t * p1[0]
        y = omt * omt * p0[1] + 2.0 * omt * t * pc[1] + t * t * p1[1]
        pts.append((x, y))
    return pts


def _build_elevation_deck(
    chamber: _ChamberSpec,
    floor_rgba: tuple[float, float, float, float],
) -> list[FloorSurface]:
    """Build a single flush elevated deck slab matching the chamber footprint without protruding corners."""
    if chamber.elevation_z <= 0.02:
        return []
    hz = chamber.elevation_z * 0.5
    if chamber.shape in ("round", "cave"):
        return [
            FloorSurface(
                name=f"deck_{chamber.room_id}",
                x=chamber.cx,
                y=chamber.cy,
                z=hz,
                half_x=chamber.radius * 0.99,
                half_y=chamber.radius * 0.99,
                half_z=hz,
                rgba=floor_rgba,
                shape="cylinder",
            )
        ]
    hx = chamber.radius * 0.94
    return [
        FloorSurface(
            name=f"deck_{chamber.room_id}",
            x=chamber.cx,
            y=chamber.cy,
            z=hz,
            half_x=hx,
            half_y=hx,
            half_z=hz,
            rgba=floor_rgba,
            shape="box",
        )
    ]


def _build_ramp_surface(
    name: str,
    p_low: tuple[float, float],
    z_low: float,
    p_high: tuple[float, float],
    z_high: float,
    half_width: float,
) -> FloorSurface:
    """Create a smooth walkable sloped ramp box whose top face connects (p_low, z_low) to (p_high, z_high)."""
    dx = p_high[0] - p_low[0]
    dy = p_high[1] - p_low[1]
    run = max(math.hypot(dx, dy), 0.5)
    dz = z_high - z_low
    yaw = math.atan2(dy, dx)
    slope = math.atan2(dz, run)
    slope_len = math.hypot(run, dz)
    half_z = 0.035
    mx = 0.5 * (p_low[0] + p_high[0])
    my = 0.5 * (p_low[1] + p_high[1])
    mz = 0.5 * (z_low + z_high)
    cx = mx + half_z * math.sin(slope) * math.cos(yaw)
    cy = my + half_z * math.sin(slope) * math.sin(yaw)
    cz = mz - half_z * math.cos(slope)
    return FloorSurface(
        name=name,
        x=cx,
        y=cy,
        z=cz,
        half_x=0.5 * slope_len,
        half_y=half_width + 0.08,
        half_z=half_z,
        yaw=yaw,
        pitch=-slope,
        rgba=(0.38, 0.44, 0.50, 1.0),
        is_ramp=True,
    )


def _spec_rounded_rotunda(rng: np.random.Generator, n_rooms: int, wall_h: float) -> tuple[list[_ChamberSpec], list[_EdgeSpec]]:
    """Central circular rotunda with radial spokes, rounded satellite silos, and curved outer arc tunnels."""
    chambers: list[_ChamberSpec] = []
    edges: list[_EdgeSpec] = []
    wcol = _WALL_PALETTES["rounded_rotunda"]

    rot_r = float(rng.uniform(2.85, 3.25))
    rot_phase = float(rng.uniform(0.0, math.pi / 6.0))
    # R0 is entry silo on west/south perimeter; R3 is the central grand rotunda
    n_sat = max(5, min(n_rooms - 1, 7))
    ring_r = rot_r + float(rng.uniform(3.9, 4.4))
    base_ang = float(rng.uniform(-0.35, 0.35))

    sat_coords: list[tuple[float, float, float]] = []
    for k in range(n_sat):
        ang = base_ang + math.pi + (2.0 * math.pi * k) / n_sat + float(rng.uniform(-0.08, 0.08))
        rad = float(rng.uniform(1.95, 2.25))
        sat_coords.append((ring_r * math.cos(ang), ring_r * math.sin(ang), rad))

    # Assign R0..R{n_rooms-1}: R0=entry silo, R1=south-east silo, R2=central rotunda (AGV/hub), rest=satellites & outer pods
    def make_silo(rid: str, cx: float, cy: float, r: float, sides: int, h_mult: float = 1.0, agv: bool = False, zone: str = "") -> _ChamberSpec:
        return _ChamberSpec(
            room_id=rid,
            cx=cx,
            cy=cy,
            radius=r,
            elevation_z=0.0,
            shape="round",
            polygon=_regular_polygon(cx, cy, r, sides, phase=rot_phase),
            wall_height=wall_h * h_mult,
            is_agv_lane=agv,
            zone_hint=zone,
            wall_rgba=wcol,
        )

    # Place R0 at satellite 0, R2 at central rotunda, R1 & R3.. on remaining satellites
    chambers.append(make_silo("R0", sat_coords[0][0], sat_coords[0][1], 2.15, 10, 1.05, zone="Zone_Entry"))
    chambers.append(make_silo("R1", sat_coords[1][0], sat_coords[1][1], sat_coords[1][2], 10, 1.0, zone="Zone_Process_Bays"))
    chambers.append(make_silo("R2", 0.0, 0.0, rot_r, 12, 1.45, agv=True, zone="Zone_AGV_Corridor"))

    sat_rids = ["R0", "R1"]
    next_idx = 3
    for k in range(2, n_sat):
        rid = f"R{next_idx}"
        next_idx += 1
        sat_rids.append(rid)
        is_vault_slot = (k == n_sat - 1)
        chambers.append(
            make_silo(
                rid,
                sat_coords[k][0],
                sat_coords[k][1],
                sat_coords[k][2],
                12 if is_vault_slot else 8,
                1.25 if is_vault_slot else 1.0,
                agv=(k == 2),
                zone="Zone_Vault" if is_vault_slot else "Zone_Process_Bays",
            )
        )

    # Extra outer-ring pods if n_rooms > n_sat + 1
    outer_r = ring_r + 5.2
    extra_k = 0
    while len(chambers) < n_rooms:
        ang = base_ang + (2.0 * math.pi * (extra_k + 0.5)) / max(1, n_rooms - n_sat - 1)
        rid = f"R{next_idx}"
        next_idx += 1
        ox, oy = outer_r * math.cos(ang), outer_r * math.sin(ang)
        chambers.append(make_silo(rid, ox, oy, 2.0, 8, 1.0, zone="Zone_Process_Bays"))
        # Connect to closest satellite
        closest = min(sat_rids[1:], key=lambda sr: math.hypot(ox - next(c.cx for c in chambers if c.room_id == sr), oy - next(c.cy for c in chambers if c.room_id == sr)))
        edges.append(_EdgeSpec(closest, rid, width=1.6, curved_offset=float(rng.uniform(-0.55, 0.55))))
        extra_k += 1

    # Spokes from central rotunda R2 to most satellites (not all, so ring loops matter!)
    for idx_s, srid in enumerate(sat_rids):
        if idx_s in (0, 1, 2, len(sat_rids) - 1) or float(rng.random()) < 0.65:
            edges.append(_EdgeSpec("R2", srid, width=1.75))

    # Curved outer ring tunnels connecting adjacent satellites around the perimeter
    for idx_s in range(len(sat_rids)):
        u = sat_rids[idx_s]
        v = sat_rids[(idx_s + 1) % len(sat_rids)]
        if idx_s == 0 or float(rng.random()) < 0.72:
            edges.append(_EdgeSpec(u, v, width=1.60, curved_offset=0.85))

    # Guarantee every satellite has at least 2 connections (never isolated, never cut-off)
    deg: dict[str, int] = {s: 0 for s in sat_rids}
    edge_set = {frozenset((e.u, e.v)) for e in edges}
    for e in edges:
        if e.u in deg:
            deg[e.u] += 1
        if e.v in deg:
            deg[e.v] += 1
    for srid in sat_rids:
        if deg[srid] < 1 or frozenset(("R2", srid)) not in edge_set and deg[srid] < 2:
            if frozenset(("R2", srid)) not in edge_set:
                edges.append(_EdgeSpec("R2", srid, width=1.75))
                edge_set.add(frozenset(("R2", srid)))

    return chambers, edges


def _spec_cavern_tunnels(rng: np.random.Generator, n_rooms: int, wall_h: float) -> tuple[list[_ChamberSpec], list[_EdgeSpec]]:
    """Organic non-grid cave caverns with jittered basalt walls and winding curved tunnels."""
    wcol = _WALL_PALETTES["cavern_tunnels"]
    centers: list[tuple[float, float, float]] = [(0.0, 0.0, 2.25)]

    # Organic Poisson-style growth along meandering subterranean branches
    attempts = 0
    while len(centers) < n_rooms and attempts < 800:
        attempts += 1
        parent = centers[int(rng.integers(0, len(centers)))]
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        r_new = float(rng.uniform(1.85, 2.55))
        dist = parent[2] + r_new + float(rng.uniform(2.1, 3.3))
        nx_c = parent[0] + dist * math.cos(ang)
        ny_c = parent[1] + dist * math.sin(ang)
        # Keep layout compact enough for good viewing & battery solvability
        if math.hypot(nx_c, ny_c) > 13.5:
            continue
        if all(math.hypot(nx_c - ox, ny_c - oy) >= (r_new + orad + 1.85) for ox, oy, orad in centers):
            centers.append((nx_c, ny_c, r_new))

    # Fallback ring placement if tight packing rejected points
    while len(centers) < n_rooms:
        k = len(centers)
        ang = 2.0 * math.pi * k / max(1, n_rooms)
        centers.append((9.5 * math.cos(ang), 9.5 * math.sin(ang), 2.05))

    # Sort spatially so R0 is westernmost entry cavern and last room is deepest cavern vault
    centers.sort(key=lambda c: c[0] + 0.25 * c[1])
    chambers: list[_ChamberSpec] = []
    for i, (cx, cy, rad) in enumerate(centers):
        rid = f"R{i}"
        chambers.append(
            _ChamberSpec(
                room_id=rid,
                cx=cx,
                cy=cy,
                radius=rad,
                elevation_z=0.0,
                shape="cave",
                polygon=_cave_polygon(rng, cx, cy, rad, sides=14, roughness=0.19),
                wall_height=wall_h * float(rng.uniform(1.05, 1.55)),
                is_agv_lane=(i in (len(centers) // 2 - 1, len(centers) // 2)),
                zone_hint="Zone_Entry" if i == 0 else ("Zone_Vault" if i == len(centers) - 1 else "Zone_Process_Bays"),
                wall_rgba=wcol,
            )
        )

    # Build MST + extra cycle tunnels using Gabriel-like non-crossing proximity edges
    g = nx.Graph()
    for c in chambers:
        g.add_node(c.room_id)
    cand_edges: list[tuple[float, int, int]] = []
    for i in range(len(chambers)):
        for j in range(i + 1, len(chambers)):
            d = math.hypot(chambers[i].cx - chambers[j].cx, chambers[i].cy - chambers[j].cy)
            cand_edges.append((d, i, j))
    cand_edges.sort()

    selected: list[tuple[int, int]] = []
    for d, i, j in cand_edges:
        u, v = f"R{i}", f"R{j}"
        if not nx.has_path(g, u, v):
            g.add_edge(u, v)
            selected.append((i, j))

    # Add 2-4 organic loop tunnels where segment does not slice through a third chamber
    extra_added = 0
    for d, i, j in cand_edges:
        if extra_added >= max(2, n_rooms // 3):
            break
        u, v = f"R{i}", f"R{j}"
        if g.has_edge(u, v) or d > 9.5:
            continue
        p_i = (chambers[i].cx, chambers[i].cy)
        p_j = (chambers[j].cx, chambers[j].cy)
        clears = True
        for k, ck in enumerate(chambers):
            if k in (i, j):
                continue
            if _point_to_seg_dist(ck.cx, ck.cy, p_i, p_j) < ck.radius + 1.35:
                clears = False
                break
        if clears:
            g.add_edge(u, v)
            selected.append((i, j))
            extra_added += 1

    edges: list[_EdgeSpec] = []
    for i, j in selected:
        ci, cj = chambers[i], chambers[j]
        dist = math.hypot(cj.cx - ci.cx, cj.cy - ci.cy)
        # Bend tunnel gently when gap is roomy and bend stays clear of other chambers
        bend = float(rng.choice([-1.0, 1.0])) * min(1.05, max(0.35, (dist - ci.radius - cj.radius) * 0.28))
        midx, midy = 0.5 * (ci.cx + cj.cx), 0.5 * (ci.cy + cj.cy)
        ux, uy = (cj.cx - ci.cx) / max(dist, 1e-6), (cj.cy - ci.cy) / max(dist, 1e-6)
        ctrl = (midx - uy * bend, midy + ux * bend)
        if any(
            k not in (i, j) and math.hypot(ctrl[0] - ck.cx, ctrl[1] - ck.cy) < ck.radius + 1.45
            for k, ck in enumerate(chambers)
        ):
            bend = 0.0
        edges.append(_EdgeSpec(ci.room_id, cj.room_id, width=float(rng.uniform(1.60, 1.95)), curved_offset=bend))

    return chambers, edges


def _spec_joined_atrium(rng: np.random.Generator, n_rooms: int, wall_h: float) -> tuple[list[_ChamberSpec], list[_EdgeSpec]]:
    """Open-plan fused irregular multi-wing halls (L/T/U mega-chambers) + chamfered/rounded annexes."""
    wcol = _WALL_PALETTES["joined_atrium"]
    # Build an L- or T- or U-shaped spine of 4 fused open-plan bays (touching with wide open portals!)
    wing_mode = str(rng.choice(["L_wing", "T_wing", "U_wing"]))
    spacing = 4.35
    if wing_mode == "L_wing":
        core_pts = [(0.0, 0.0), (spacing, 0.0), (2 * spacing, 0.0), (2 * spacing, spacing)]
        core_links = [(0, 1), (1, 2), (2, 3)]
        annex_candidates = [
            (0.0, spacing + 1.5, 0, "round"),
            (spacing, -spacing - 1.3, 1, "cave"),
            (spacing, spacing + 1.5, 1, "joined"),
            (3 * spacing + 1.2, spacing, 3, "round"),
            (2 * spacing, 2 * spacing + 1.4, 3, "joined"),
            (3 * spacing + 1.2, 0.0, 2, "joined"),
        ]
    elif wing_mode == "T_wing":
        core_pts = [(0.0, 0.0), (spacing, 0.0), (2 * spacing, 0.0), (spacing, spacing)]
        core_links = [(0, 1), (1, 2), (1, 3)]
        annex_candidates = [
            (spacing, -spacing - 1.4, 1, "round"),
            (0.0, spacing + 1.5, 0, "joined"),
            (2 * spacing, spacing + 1.5, 2, "round"),
            (spacing, 2 * spacing + 1.4, 3, "cave"),
            (3 * spacing + 1.3, 0.0, 2, "round"),
            (0.0, -spacing - 1.4, 0, "joined"),
        ]
    else:
        core_pts = [(0.0, 0.0), (spacing, 0.0), (2 * spacing, 0.0), (0.0, spacing), (2 * spacing, spacing)]
        core_links = [(0, 1), (1, 2), (0, 3), (2, 4)]
        annex_candidates = [
            (spacing, spacing + 2.1, 3, "round"),
            (spacing, -spacing - 1.4, 1, "cave"),
            (3 * spacing + 1.3, 0.0, 2, "joined"),
            (3 * spacing + 1.3, spacing, 4, "round"),
            (0.0, 2 * spacing + 1.5, 3, "joined"),
        ]

    chambers: list[_ChamberSpec] = []
    edges: list[_EdgeSpec] = []
    for idx, (cx, cy) in enumerate(core_pts):
        rid = f"R{idx}"
        chambers.append(
            _ChamberSpec(
                room_id=rid,
                cx=cx,
                cy=cy,
                radius=2.25,
                elevation_z=0.0,
                shape="joined",
                polygon=_rect_polygon(cx, cy, 2.20, 2.20, chamfer=0.45),
                wall_height=wall_h * 1.35,
                is_agv_lane=(idx in (1, 2)),
                zone_hint="Zone_Entry" if idx == 0 else "Zone_AGV_Corridor",
                wall_rgba=wcol,
            )
        )
    for u_i, v_i in core_links:
        edges.append(_EdgeSpec(f"R{u_i}", f"R{v_i}", width=3.15, joined=True))

    rng.shuffle(annex_candidates)
    for ax, ay, parent_i, shp in annex_candidates:
        if len(chambers) >= n_rooms:
            break
        rid = f"R{len(chambers)}"
        rad = float(rng.uniform(2.0, 2.35))
        if shp == "round":
            poly = _regular_polygon(ax, ay, rad, 10)
        elif shp == "cave":
            poly = _cave_polygon(rng, ax, ay, rad, sides=12, roughness=0.14)
        else:
            poly = _rect_polygon(ax, ay, rad * 0.92, rad * 0.92, yaw=float(rng.uniform(-0.22, 0.22)), chamfer=0.4)
        chambers.append(
            _ChamberSpec(
                room_id=rid,
                cx=ax,
                cy=ay,
                radius=rad,
                elevation_z=0.0,
                shape=shp,  # type: ignore[arg-type]
                polygon=poly,
                wall_height=wall_h * (1.2 if len(chambers) == n_rooms - 1 else 1.0),
                zone_hint="Zone_Vault" if len(chambers) == n_rooms - 1 else "Zone_Process_Bays",
                wall_rgba=wcol,
            )
        )
        edges.append(_EdgeSpec(f"R{parent_i}", rid, width=1.75))

    # Add a scenic loop bridge between two outer chambers if clear
    if len(chambers) >= 6:
        for i in range(len(core_pts), len(chambers)):
            for j in range(i + 1, len(chambers)):
                d = math.hypot(chambers[i].cx - chambers[j].cx, chambers[i].cy - chambers[j].cy)
                if 4.5 <= d <= 7.8:
                    p_i, p_j = (chambers[i].cx, chambers[i].cy), (chambers[j].cx, chambers[j].cy)
                    if all(
                        k in (i, j) or _point_to_seg_dist(ck.cx, ck.cy, p_i, p_j) > ck.radius + 1.25
                        for k, ck in enumerate(chambers)
                    ):
                        edges.append(_EdgeSpec(chambers[i].room_id, chambers[j].room_id, width=1.65, curved_offset=0.55))
                        break
            else:
                continue
            break

    return chambers, edges


def _spec_vertical_mezzanine(rng: np.random.Generator, n_rooms: int, wall_h: float) -> tuple[list[_ChamberSpec], list[_EdgeSpec]]:
    """True 3D multi-elevation plant: Ground level (z=0.0) -> 8.5 deg ramps -> Mezzanine (z=0.55) -> Upper Deck (z=1.10)."""
    wcol = _WALL_PALETTES["vertical_mezzanine"]
    z1 = 0.55
    z2 = 1.10
    # Ramp runs between portals are >= 3.6m (slope <= 8.7 deg).
    flip = -1.0 if int(rng.integers(0, 2)) == 1 else 1.0
    slots: list[tuple[float, float, float, float, Literal["rect", "round", "cave", "joined", "terrace"], bool, str]] = [
        (0.0, 0.0, 2.25, 0.0, "round", False, "Zone_Entry"),                          # R0 ground entry rotunda
        (5.6, 0.0, 2.25, 0.0, "joined", True, "Zone_AGV_Corridor"),                    # R1 ground process hall
        (11.2, 0.0, 2.25, 0.0, "joined", True, "Zone_AGV_Corridor"),                   # R2 ground east hall
        (0.0, 8.2 * flip, 2.30, z1, "terrace", False, "Zone_Process_Bays"),            # R3 mezzanine west (via ramp from R0)
        (5.6, 8.2 * flip, 2.30, z1, "terrace", False, "Zone_Process_Bays"),            # R4 mezzanine center
        (11.2, 8.2 * flip, 2.30, z1, "terrace", False, "Zone_Process_Bays"),           # R5 mezzanine east (via ramp from R2)
        (16.8, 4.1 * flip, 2.35, z1, "round", False, "Zone_Process_Bays"),             # R6 elevated rotunda hub
        (16.8, 12.4 * flip, 2.40, z2, "terrace", False, "Zone_Vault"),                 # R7 high upper penthouse vault (z=1.10!)
        (5.6, -6.2 * flip, 2.15, 0.0, "cave", False, "Zone_Process_Bays"),             # R8 lower cavern annex
        (11.2, -6.2 * flip, 2.15, 0.0, "round", False, "Zone_Process_Bays"),           # R9 lower south silo
        (0.0, 14.4 * flip, 2.15, z1, "round", False, "Zone_Process_Bays"),             # R10 north-west deck pod
        (11.2, 14.4 * flip, 2.15, z2, "terrace", False, "Zone_Process_Bays"),          # R11 upper north terrace
    ]
    chambers: list[_ChamberSpec] = []
    for idx in range(min(n_rooms, len(slots))):
        cx, cy, rad, ez, shp, agv, zn = slots[idx]
        if shp == "round":
            poly = _regular_polygon(cx, cy, rad, 10)
        elif shp == "cave":
            poly = _cave_polygon(rng, cx, cy, rad, sides=12, roughness=0.15)
        else:
            poly = _rect_polygon(cx, cy, rad * 0.94, rad * 0.94, chamfer=0.42)
        chambers.append(
            _ChamberSpec(
                room_id=f"R{idx}",
                cx=cx,
                cy=cy,
                radius=rad,
                elevation_z=ez,
                shape=shp,
                polygon=poly,
                wall_height=wall_h * (1.25 if ez > 0 else 1.1),
                is_agv_lane=agv,
                zone_hint=zn,
                wall_rgba=wcol,
            )
        )

    edge_pairs: list[tuple[int, int, float, bool]] = [
        (0, 1, 1.9, False),
        (1, 2, 1.9, False),
        (0, 3, 1.85, True),   # Ramp 1: ground R0 -> mezzanine R3 (run ~3.7m)
        (2, 5, 1.85, True),   # Ramp 2: ground R2 -> mezzanine R5 (run ~3.7m)
        (3, 4, 2.1, False),   # Upper mezzanine bridge
        (4, 5, 2.1, False),
        (5, 6, 1.8, False),
        (6, 7, 1.85, True),   # Ramp 3: mezzanine R6 (0.55) -> upper vault R7 (1.10)
        (1, 8, 1.65, False),
        (2, 9, 1.65, False),
        (8, 9, 1.65, False),
        (3, 10, 1.65, False),
        (7, 11, 1.75, False),
    ]
    edges: list[_EdgeSpec] = []
    for u_i, v_i, w, is_r in edge_pairs:
        if u_i < len(chambers) and v_i < len(chambers):
            edges.append(_EdgeSpec(f"R{u_i}", f"R{v_i}", width=w, is_ramp=is_r))
    return chambers, edges


def _spec_vertical_shaft(rng: np.random.Generator, n_rooms: int, wall_h: float) -> tuple[list[_ChamberSpec], list[_EdgeSpec]]:
    """North-south elongated vertical shaft spine with staggered alternating pods, chicanes, and elevated north deck."""
    wcol = _WALL_PALETTES["vertical_shaft"]
    chambers: list[_ChamberSpec] = []
    edges: list[_EdgeSpec] = []

    n_spine = max(4, min(6, (n_rooms + 1) // 2))
    spine_ids: list[str] = []
    cur_x, cur_y = 0.0, 0.0
    for k in range(n_spine):
        rid = f"R{len(chambers)}"
        spine_ids.append(rid)
        ez = 0.55 if k == n_spine - 1 else 0.0
        rad = 2.25 if k in (0, n_spine - 1) else 2.05
        shp: Literal["rect", "round", "cave", "joined", "terrace"] = (
            "round" if k % 2 == 0 else ("terrace" if ez > 0 else "joined")
        )
        poly = _regular_polygon(cur_x, cur_y, rad, 10) if shp == "round" else _rect_polygon(cur_x, cur_y, rad * 0.92, rad * 0.92, chamfer=0.4)
        chambers.append(
            _ChamberSpec(
                room_id=rid,
                cx=cur_x,
                cy=cur_y,
                radius=rad,
                elevation_z=ez,
                shape=shp,
                polygon=poly,
                wall_height=wall_h * (1.3 if k == n_spine - 1 else 1.05),
                is_agv_lane=(0 < k < n_spine - 1),
                zone_hint="Zone_Entry" if k == 0 else ("Zone_Vault" if k == n_spine - 1 else "Zone_AGV_Corridor"),
                wall_rgba=wcol,
            )
        )
        if k > 0:
            prev_ez = chambers[-2].elevation_z
            edges.append(_EdgeSpec(spine_ids[k - 1], rid, width=1.85, is_ramp=(abs(ez - prev_ez) > 0.05)))
        # Advance northward with a gentle chicane sway; give extra run for the final ramp
        step_y = 8.4 if k == n_spine - 2 else float(rng.uniform(5.2, 6.2))
        sway_x = 0.0 if k == n_spine - 2 else float(rng.uniform(-1.3, 1.3))
        cur_x += sway_x
        cur_y += step_y

    # Attach staggered alternating left/right industrial pods along the vertical spine
    pod_side = 1.0
    pod_rids_left: list[str] = []
    pod_rids_right: list[str] = []
    spine_idx = 0
    while len(chambers) < n_rooms:
        host = chambers[spine_idx % max(1, n_spine - 1)]
        rid = f"R{len(chambers)}"
        rad = float(rng.uniform(1.95, 2.25))
        px = host.cx + pod_side * float(rng.uniform(5.6, 6.5))
        py = host.cy + float(rng.uniform(-0.8, 0.8))
        shp_p: Literal["rect", "round", "cave", "joined", "terrace"] = "cave" if len(chambers) % 2 == 0 else "round"
        poly_p = _cave_polygon(rng, px, py, rad, sides=12, roughness=0.16) if shp_p == "cave" else _regular_polygon(px, py, rad, 8)
        chambers.append(
            _ChamberSpec(
                room_id=rid,
                cx=px,
                cy=py,
                radius=rad,
                elevation_z=host.elevation_z,
                shape=shp_p,
                polygon=poly_p,
                wall_height=wall_h * 1.05,
                zone_hint="Zone_Process_Bays",
                wall_rgba=wcol,
            )
        )
        edges.append(_EdgeSpec(host.room_id, rid, width=1.65, curved_offset=float(rng.uniform(-0.45, 0.45))))
        if pod_side > 0:
            if pod_rids_right:
                prev_r = next(c for c in chambers if c.room_id == pod_rids_right[-1])
                if math.hypot(px - prev_r.cx, py - prev_r.cy) <= 8.5:
                    edges.append(_EdgeSpec(prev_r.room_id, rid, width=1.60, curved_offset=0.5))
            pod_rids_right.append(rid)
        else:
            if pod_rids_left:
                prev_l = next(c for c in chambers if c.room_id == pod_rids_left[-1])
                if math.hypot(px - prev_l.cx, py - prev_l.cy) <= 8.5:
                    edges.append(_EdgeSpec(prev_l.room_id, rid, width=1.60, curved_offset=-0.5))
            pod_rids_left.append(rid)
        pod_side *= -1.0
        spine_idx += 1

    return chambers, edges


def _spec_hybrid_complex(rng: np.random.Generator, n_rooms: int, wall_h: float) -> tuple[list[_ChamberSpec], list[_EdgeSpec]]:
    """Combined facility: rounded entry rotunda -> joined open atrium -> 3D ramp to mezzanine -> cave bypass -> circular vault."""
    flip = -1.0 if int(rng.integers(0, 2)) == 1 else 1.0
    z_mezz = 0.55
    base_nodes: list[tuple[float, float, float, float, Literal["rect", "round", "cave", "joined", "terrace"], bool, str, tuple[float, float, float, float]]] = [
        (0.0, 0.0, 2.55, 0.0, "round", False, "Zone_Entry", _WALL_PALETTES["rounded_rotunda"]),               # R0 rounded entry rotunda
        (5.5, 0.0, 2.25, 0.0, "joined", True, "Zone_AGV_Corridor", _WALL_PALETTES["joined_atrium"]),          # R1 joined open hall W
        (9.85, 0.0, 2.25, 0.0, "joined", True, "Zone_AGV_Corridor", _WALL_PALETTES["joined_atrium"]),         # R2 joined open hall E (fused to R1!)
        (5.5, -5.8 * flip, 2.35, 0.0, "cave", False, "Zone_Process_Bays", _WALL_PALETTES["cavern_tunnels"]),  # R3 subterranean cave chamber W
        (11.8, -5.5 * flip, 2.40, 0.0, "cave", False, "Zone_Process_Bays", _WALL_PALETTES["cavern_tunnels"]), # R4 subterranean cave chamber E
        (5.5, 8.2 * flip, 2.35, z_mezz, "terrace", False, "Zone_Process_Bays", _WALL_PALETTES["vertical_mezzanine"]), # R5 raised mezzanine W (via ramp from R1)
        (11.2, 8.2 * flip, 2.35, z_mezz, "terrace", False, "Zone_Process_Bays", _WALL_PALETTES["vertical_mezzanine"]),# R6 raised mezzanine E
        (16.2, 0.0, 2.60, 0.0, "round", False, "Zone_Vault", _WALL_PALETTES["rounded_rotunda"]),              # R7 circular east vault
        (16.2, 8.2 * flip, 2.25, z_mezz, "round", False, "Zone_Process_Bays", _WALL_PALETTES["vertical_mezzanine"]),  # R8 upper-east turret
        (0.0, -6.2 * flip, 2.15, 0.0, "cave", False, "Zone_Process_Bays", _WALL_PALETTES["cavern_tunnels"]),  # R9 west cave pocket
        (0.0, 8.2 * flip, 2.20, z_mezz, "terrace", False, "Zone_Process_Bays", _WALL_PALETTES["vertical_mezzanine"]), # R10 west upper terrace
        (16.2, -6.4 * flip, 2.20, 0.0, "cave", False, "Zone_Process_Bays", _WALL_PALETTES["cavern_tunnels"]), # R11 south-east cavern
    ]

    chambers: list[_ChamberSpec] = []
    for idx in range(min(n_rooms, len(base_nodes))):
        cx, cy, rad, ez, shp, agv, zn, wc = base_nodes[idx]
        if shp == "round":
            poly = _regular_polygon(cx, cy, rad, 12)
        elif shp == "cave":
            poly = _cave_polygon(rng, cx, cy, rad, sides=14, roughness=0.20)
        elif shp == "joined":
            poly = _rect_polygon(cx, cy, 2.20, 2.20, chamfer=0.45)
        else:
            poly = _rect_polygon(cx, cy, rad * 0.94, rad * 0.94, chamfer=0.42)
        chambers.append(
            _ChamberSpec(
                room_id=f"R{idx}",
                cx=cx,
                cy=cy,
                radius=rad,
                elevation_z=ez,
                shape=shp,
                polygon=poly,
                wall_height=wall_h * (1.4 if shp == "cave" else (1.25 if ez > 0 else 1.15)),
                is_agv_lane=agv,
                zone_hint=zn,
                wall_rgba=wc,
            )
        )

    raw_edges: list[tuple[int, int, float, float, bool, bool]] = [
        (0, 1, 1.85, 0.0, False, False),
        (1, 2, 3.15, 0.0, True, False),             # Fused open-plan atrium!
        (1, 3, 1.70, 0.55 * flip, False, False),    # Curved tunnel into cavern
        (3, 4, 1.75, -0.75 * flip, False, False),   # Winding cavern tunnel
        (4, 7, 1.70, 0.65 * flip, False, False),    # Cave loop into circular vault
        (2, 7, 1.80, 0.0, False, False),            # Direct vault approach
        (1, 5, 1.85, 0.0, False, True),             # Ramp up to mezzanine W!
        (5, 6, 2.00, 0.0, False, False),            # Upper mezzanine catwalk
        (6, 2, 1.85, 0.0, False, True),             # Ramp down to atrium E!
        (6, 8, 1.75, 0.0, False, False),
        (0, 9, 1.65, -0.45 * flip, False, False),
        (9, 3, 1.65, 0.45 * flip, False, False),
        (5, 10, 1.75, 0.0, False, False),
        (4, 11, 1.65, 0.40 * flip, False, False),
        (11, 7, 1.65, -0.40 * flip, False, False),
    ]
    edges: list[_EdgeSpec] = []
    for u_i, v_i, w, bend, jnd, is_r in raw_edges:
        if u_i < len(chambers) and v_i < len(chambers):
            edges.append(_EdgeSpec(f"R{u_i}", f"R{v_i}", width=w, curved_offset=bend, joined=jnd, is_ramp=is_r))
    return chambers, edges


def generate_complex_layout(
    rng: np.random.Generator,
    n_rooms: int,
    *,
    style: ComplexStyle = "random",
    vault_id: str | None = None,
    motorized_door_id: str = "DR-101",
    interlock_entity: str | None = None,
    cfg: EnvConfig | None = None,
) -> GeneratedLayout:
    """Generate a watertight, drivable non-grid 3D facility layout with rooms, walls, tunnels, ramps, and pillars."""
    c = cfg or EnvConfig()
    chosen_style = (
        COMPLEX_LAYOUT_STYLES[int(rng.integers(0, len(COMPLEX_LAYOUT_STYLES)))]
        if style == "random"
        else str(style)
    )
    builders = {
        "rounded_rotunda": _spec_rounded_rotunda,
        "cavern_tunnels": _spec_cavern_tunnels,
        "joined_atrium": _spec_joined_atrium,
        "vertical_mezzanine": _spec_vertical_mezzanine,
        "vertical_shaft": _spec_vertical_shaft,
        "hybrid_complex": _spec_hybrid_complex,
    }
    if chosen_style not in builders:
        raise ValueError(f"Unknown complex layout style: {chosen_style!r}")

    chambers, edge_specs = builders[chosen_style](rng, n_rooms, c.wall_height)
    cmap = {ch.room_id: ch for ch in chambers}

    # Build topology graph
    g = nx.Graph()
    for ch in chambers:
        g.add_node(ch.room_id)
    for e in edge_specs:
        g.add_edge(e.u, e.v)

    # Identify vault room (default: room farthest from R0 by graph distance)
    if vault_id is None or vault_id not in cmap:
        dists = nx.single_source_shortest_path_length(g, "R0")
        vault_id = max(
            (ch.room_id for ch in chambers if ch.room_id != "R0"),
            key=lambda r: (dists.get(r, 0), math.hypot(cmap[r].cx - cmap["R0"].cx, cmap[r].cy - cmap["R0"].cy)),
        )

    # Compute exact portal cutouts per chamber & build tunnel/ramp geometry
    chamber_portals: dict[str, list[tuple[tuple[float, float], tuple[float, float], float]]] = {ch.room_id: [] for ch in chambers}
    walls: list[WallSegment] = []
    doorways: list[Doorway] = []
    floor_surfaces: list[FloorSurface] = []
    tunnel_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    edge_centerlines: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {}
    w_idx = 0
    motorized_assigned = False
    wall_t = c.wall_thickness
    floor_col = _FLOOR_PALETTES[chosen_style]

    for ch in chambers:
        floor_surfaces.extend(_build_elevation_deck(ch, floor_col))

    for e_i, edge in enumerate(edge_specs):
        cu, cv = cmap[edge.u], cmap[edge.v]
        dx, dy = cv.cx - cu.cx, cv.cy - cu.cy
        dist = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / dist, dy / dist

        pu_x, pu_y, _ = _ray_polygon_hit(cu.cx, cu.cy, ux, uy, cu.polygon)
        pv_x, pv_y, _ = _ray_polygon_hit(cv.cx, cv.cy, -ux, -uy, cv.polygon)

        half_w = edge.width * 0.5
        chamber_portals[edge.u].append(((pu_x, pu_y), (ux, uy), half_w + 0.08))
        chamber_portals[edge.v].append(((pv_x, pv_y), (-ux, -uy), half_w + 0.08))

        mid_x, mid_y = 0.5 * (pu_x + pv_x), 0.5 * (pu_y + pv_y)
        portal_gap = math.hypot(pv_x - pu_x, pv_y - pu_y)
        tunnel_segments.append(((cu.cx, cu.cy), (cv.cx, cv.cy)))

        # Only create motorized doors when electrically interlocked (never ordinary motorized doors).
        is_motorized = False
        did: str | None = None
        if (
            interlock_entity is not None
            and not motorized_assigned
            and vault_id in (edge.u, edge.v)
            and not edge.is_ramp
            and not edge.joined
        ):
            is_motorized = True
            motorized_assigned = True
            did = motorized_door_id

        door_yaw = math.atan2(uy, ux) + math.pi * 0.5
        orient: Literal["horizontal", "vertical", "angled"]
        if abs(math.sin(door_yaw)) < 0.15:
            orient = "horizontal"
        elif abs(math.cos(door_yaw)) < 0.15:
            orient = "vertical"
        else:
            orient = "angled"
        door_z = min(cu.elevation_z, cv.elevation_z)
        doorways.append(
            Doorway(
                room_a=min(edge.u, edge.v),
                room_b=max(edge.u, edge.v),
                x=mid_x,
                y=mid_y,
                orientation=orient,
                width=edge.width,
                door_id=did,
                motorized=is_motorized,
                initially_closed=is_motorized,
                interlock_entity=interlock_entity if is_motorized else None,
                yaw=door_yaw,
                z_base=door_z,
            )
        )

        # Build ramp slab if elevations differ
        dz = cv.elevation_z - cu.elevation_z
        if abs(dz) > 0.04:
            if dz > 0:
                p_lo, z_lo, p_hi, z_hi = (pu_x, pu_y), cu.elevation_z, (pv_x, pv_y), cv.elevation_z
            else:
                p_lo, z_lo, p_hi, z_hi = (pv_x, pv_y), cv.elevation_z, (pu_x, pu_y), cu.elevation_z
            floor_surfaces.append(_build_ramp_surface(f"ramp_{e_i}", p_lo, z_lo, p_hi, z_hi, half_w))
        elif cu.elevation_z > 0.04 and cv.elevation_z > 0.04 and portal_gap > 0.25:
            # Elevated catwalk bridge slab between two high mezzanine rooms
            hz_b = cu.elevation_z * 0.5
            floor_surfaces.append(
                FloorSurface(
                    name=f"bridge_{e_i}",
                    x=mid_x,
                    y=mid_y,
                    z=hz_b,
                    half_x=0.5 * portal_gap + 0.45,
                    half_y=half_w + 0.10,
                    half_z=hz_b,
                    yaw=math.atan2(uy, ux),
                    rgba=(0.34, 0.40, 0.48, 1.0),
                )
            )

        # Build side walls for tunnels & ramps (skip when rooms are directly fused with tiny gap)
        if portal_gap > 0.30 and not edge.joined:
            nx_v, ny_v = -uy, ux
            if abs(edge.curved_offset) > 0.12 and abs(dz) <= 0.04:
                pc = (mid_x + nx_v * edge.curved_offset, mid_y + ny_v * edge.curved_offset)
                cl = _sample_bezier((pu_x, pu_y), pc, (pv_x, pv_y), n_seg=5)
            else:
                cl = [(pu_x, pu_y), (pv_x, pv_y)]
            edge_centerlines[(edge.u, edge.v)] = tuple(cl)
            edge_centerlines[(edge.v, edge.u)] = tuple(reversed(cl))

            left_pts: list[tuple[float, float]] = []
            right_pts: list[tuple[float, float]] = []
            for k, pt in enumerate(cl):
                if k == 0:
                    tx, ty = cl[1][0] - cl[0][0], cl[1][1] - cl[0][1]
                elif k == len(cl) - 1:
                    tx, ty = cl[-1][0] - cl[-2][0], cl[-1][1] - cl[-2][1]
                else:
                    tx, ty = cl[k + 1][0] - cl[k - 1][0], cl[k + 1][1] - cl[k - 1][1]
                tlen = max(math.hypot(tx, ty), 1e-6)
                lnx, lny = -ty / tlen, tx / tlen
                # Organic cave tunnels gently breathe in width mid-span
                w_local = half_w + (0.12 * math.sin(math.pi * k / max(1, len(cl) - 1)) if chosen_style == "cavern_tunnels" else 0.0)
                left_pts.append((pt[0] + w_local * lnx, pt[1] + w_local * lny))
                right_pts.append((pt[0] - w_local * lnx, pt[1] - w_local * lny))

            t_zbase = min(cu.elevation_z, cv.elevation_z)
            t_height = max(cu.elevation_z, cv.elevation_z) - t_zbase + (0.72 if abs(dz) > 0.04 else min(cu.wall_height, cv.wall_height))
            t_rgba = cu.wall_rgba or _WALL_PALETTES[chosen_style]
            for chain in (left_pts, right_pts):
                for a, b in zip(chain[:-1], chain[1:]):
                    ws = _make_wall_segment(
                        f"wall_{w_idx}",
                        a,
                        b,
                        height=t_height,
                        thickness=wall_t,
                        z_base=t_zbase,
                        rgba=t_rgba,
                        overlap=0.06,
                    )
                    if ws is not None:
                        walls.append(ws)
                        w_idx += 1
        else:
            edge_centerlines[(edge.u, edge.v)] = ((mid_x, mid_y),)
            edge_centerlines[(edge.v, edge.u)] = ((mid_x, mid_y),)

    # Ensure the interlocked door exists when interlock_entity is requested
    if interlock_entity is not None and not motorized_assigned:
        for i_d, dw in enumerate(doorways):
            if vault_id in (dw.room_a, dw.room_b):
                doorways[i_d] = Doorway(
                    room_a=dw.room_a,
                    room_b=dw.room_b,
                    x=dw.x,
                    y=dw.y,
                    orientation=dw.orientation,
                    width=dw.width,
                    door_id=motorized_door_id,
                    motorized=True,
                    initially_closed=True,
                    interlock_entity=interlock_entity,
                    yaw=dw.yaw,
                    z_base=dw.z_base,
                )
                break

    # Emit chamber perimeter walls clipped cleanly against every portal cutout
    for ch in chambers:
        poly = ch.polygon
        portals = chamber_portals[ch.room_id]
        n_v = len(poly)
        for i in range(n_v):
            segs: list[tuple[tuple[float, float], tuple[float, float]]] = [(poly[i], poly[(i + 1) % n_v])]
            for p_xy, p_dir, p_hw in portals:
                nxt_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
                for s1, s2 in segs:
                    nxt_segs.extend(_clip_segment_against_portal(s1, s2, p_xy, p_dir, p_hw))
                segs = nxt_segs
            for s1, s2 in segs:
                ws = _make_wall_segment(
                    f"wall_{w_idx}",
                    s1,
                    s2,
                    height=ch.wall_height,
                    thickness=wall_t,
                    z_base=ch.elevation_z,
                    rgba=ch.wall_rgba,
                    overlap=0.05,
                )
                if ws is not None:
                    walls.append(ws)
                    w_idx += 1

    # Add interior cylindrical columns / cave stalagmites inside larger chambers (clearance-verified!)
    pillars: list[StaticObstacle] = []
    p_idx = 1
    for ch in chambers:
        if ch.room_id == "R0":
            continue
        if ch.shape == "round" and ch.radius >= 2.75:
            # Ring of 3 architectural columns inside grand rotunda
            for k in range(3):
                ang = 0.4 + 2.0 * math.pi * k / 3.0
                px = ch.cx + 1.35 * math.cos(ang)
                py = ch.cy + 1.35 * math.sin(ang)
                if all(_point_to_seg_dist(px, py, a, b) > 0.90 for a, b in tunnel_segments):
                    pillars.append(
                        StaticObstacle(
                            obstacle_id=f"COL-{p_idx}",
                            room_id=ch.room_id,
                            label="structural_column",
                            x=px,
                            y=py,
                            half_x=0.20,
                            half_y=0.20,
                            height=ch.wall_height * 1.1,
                            mass_kg=500.0,
                            z_base=ch.elevation_z,
                            shape="cylinder",
                        )
                    )
                    p_idx += 1
        elif ch.shape == "cave" and ch.radius >= 2.20:
            # Organic rock stalagmite pillar offset from cavern center
            for _ in range(12):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist_p = float(rng.uniform(0.95, ch.radius * 0.52))
                px = ch.cx + dist_p * math.cos(ang)
                py = ch.cy + dist_p * math.sin(ang)
                if all(_point_to_seg_dist(px, py, a, b) > 0.95 for a, b in tunnel_segments):
                    pillars.append(
                        StaticObstacle(
                            obstacle_id=f"ROCK-{p_idx}",
                            room_id=ch.room_id,
                            label="cave_rock_pillar",
                            x=px,
                            y=py,
                            half_x=float(rng.uniform(0.18, 0.26)),
                            half_y=0.22,
                            height=float(rng.uniform(0.85, 1.55)),
                            mass_kg=600.0,
                            z_base=ch.elevation_z,
                            shape="cylinder",
                        )
                    )
                    p_idx += 1
                    break

    # Build final Room dataclasses
    rooms: list[Room] = []
    for idx, ch in enumerate(chambers):
        rooms.append(
            Room(
                room_id=ch.room_id,
                name=_CHAMBER_NAMES[idx % len(_CHAMBER_NAMES)],
                grid_x=int(round(ch.cx / 4.0)),
                grid_y=int(round(ch.cy / 4.0)),
                center_x=round(ch.cx, 3),
                center_y=round(ch.cy, 3),
                size=round(ch.radius * 2.0, 3),
                neighbors=tuple(sorted(g.neighbors(ch.room_id))),
                is_agv_lane=ch.is_agv_lane,
                is_dark=(ch.room_id == vault_id),
                legacy_units=(idx in (1, 2)),
                elevation_z=ch.elevation_z,
                radius=round(ch.radius, 3),
                shape=ch.shape,
                polygon=ch.polygon,
                zone_hint=ch.zone_hint,
            )
        )

    all_x = [pt[0] for ch in chambers for pt in ch.polygon] + [w.x for w in walls]
    all_y = [pt[1] for ch in chambers for pt in ch.polygon] + [w.y for w in walls]
    pad = 1.2
    bounds = (min(all_x) - pad, max(all_x) + pad, min(all_y) - pad, max(all_y) + pad)
    agv_ids = tuple(r.room_id for r in rooms if r.is_agv_lane) or (rooms[1].room_id,)

    return GeneratedLayout(
        style=chosen_style,
        rooms=tuple(rooms),
        doorways=tuple(doorways),
        walls=tuple(walls),
        floor_surfaces=tuple(floor_surfaces),
        pillars=tuple(pillars),
        agv_ids=agv_ids,
        bounds=bounds,
        graph=g,
        edge_centerlines=edge_centerlines,
    )
