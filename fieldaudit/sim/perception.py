"""Runtime ground-truth optical perception emulating realistic single-frame VLM recognition (zero VLM at runtime)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from fieldaudit.constants import SENSOR_THRESHOLDS
from fieldaudit.sim.builder import wrap_angle as _wrap_angle

if TYPE_CHECKING:
    from fieldaudit.sim.controller import SimController


@dataclass(frozen=True)
class CameraFrustum:
    eye_x: float
    eye_y: float
    eye_z: float
    pan_world_rad: float
    tilt_rad: float
    zoom: float
    hfov_deg: float
    vfov_deg: float
    image_width: int = 640
    image_height: int = 480
    max_range_m: float = 7.5
    ocr_max_range_m: float = 3.5


@dataclass(frozen=True)
class ObservedObject:
    category: str
    position_zone: str
    vertical_zone: str
    true_distance_m: float
    visibility_frac: float
    angular_width_px: float
    resolution_tier: str
    appearance: str
    short_desc: str
    ocr_text: str | None = None
    occluded_by: str | None = None
    salience: float = 1.0


def _with_article(phrase: str) -> str:
    p = phrase.strip()
    if not p:
        return p
    first = p.split()[0].lower()
    if first in ("a", "an", "the", "several", "multiple"):
        return p
    art = "an" if first[0] in "aeiou" and not first.startswith(("uni", "use", "one")) else "a"
    return f"{art} {p}"


def _cap_first(text: str) -> str:
    return text[0].upper() + text[1:] if text else text


def compute_camera_frustum(
    controller: SimController,
    *,
    pan_deg: float = 0.0,
    tilt_deg: float = 0.0,
    zoom: float = 1.0,
    image_width: int = 640,
    image_height: int = 480,
) -> CameraFrustum:
    """Compute world-space 3D camera frustum from robot pose + (pan, tilt, zoom)."""
    rx, ry, yaw = controller._true_xy_yaw()
    rz = float(controller.data.xpos[controller._chassis_body_id][2])
    z_clamped = max(1.0, min(4.0, float(zoom)))
    pan_clamped = max(-120.0, min(120.0, float(pan_deg)))
    tilt_clamped = max(-35.0, min(35.0, float(tilt_deg)))

    base_vfov = 68.0
    vfov = base_vfov / z_clamped
    aspect = image_width / max(1, image_height)
    hfov = math.degrees(2.0 * math.atan(math.tan(math.radians(vfov * 0.5)) * aspect))

    pan_world = _wrap_angle(yaw + math.radians(pan_clamped))
    eye_x = rx + 0.18 * math.cos(yaw)
    eye_y = ry + 0.18 * math.sin(yaw)
    eye_z = rz + 0.24
    vis_range = min(11.0, max(7.5, controller.config.visual_range * 2.2) * (1.0 + 0.35 * (z_clamped - 1.0)))
    ocr_range = min(6.5, controller.config.visual_range * 1.05 * z_clamped)
    return CameraFrustum(
        eye_x=eye_x,
        eye_y=eye_y,
        eye_z=eye_z,
        pan_world_rad=pan_world,
        tilt_rad=math.radians(tilt_clamped),
        zoom=z_clamped,
        hfov_deg=hfov,
        vfov_deg=vfov,
        image_width=image_width,
        image_height=image_height,
        max_range_m=vis_range,
        ocr_max_range_m=ocr_range,
    )


def _classify_occluder(gname: str) -> str:
    if gname.startswith("wall_"):
        return "a wall"
    if gname.startswith("geom_DR"):
        return "a barrier door"
    if gname.startswith("static_"):
        return "a rack or column"
    if gname.startswith("geom_DEB") or gname.startswith("stripe_DEB"):
        return "a crate"
    if gname.startswith(("eq_", "mech_", "geom_MV", "geom_BKR", "geom_EF", "geom_LT")):
        return "foreground equipment"
    if gname.startswith(("agv_", "geom_agv", "tech_", "geom_tech")):
        return "a foreground figure or cart"
    return "a foreground structure"


def _raycast_visibility(
    controller: SimController,
    frustum: CameraFrustum,
    tx: float,
    ty: float,
    tz: float,
    target_radius: float = 0.16,
    target_height: float = 0.24,
    *,
    own_prefixes: tuple[str, ...] = (),
    ignore_floor: bool = True,
) -> tuple[float, str | None]:
    """Multi-ray MuJoCo mj_ray occlusion probe returning (visibility_fraction_0_to_1, occluder_kind)."""
    dx, dy = tx - frustum.eye_x, ty - frustum.eye_y
    horiz = math.hypot(dx, dy)
    if horiz < 1e-4:
        return 1.0, None
    nx, ny = -dy / horiz, dx / horiz
    offsets = (
        (0.0, 0.0, 0.0),
        (nx * target_radius * 0.65, ny * target_radius * 0.65, 0.0),
        (-nx * target_radius * 0.65, -ny * target_radius * 0.65, 0.0),
        (0.0, 0.0, target_height * 0.4),
        (0.0, 0.0, -target_height * 0.3),
    )
    pnt = np.array([frustum.eye_x, frustum.eye_y, frustum.eye_z], dtype=np.float64)
    vec = np.zeros(3, dtype=np.float64)
    geomgroup = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    hit_geom = np.array([-1], dtype=np.int32)
    robot_body = controller._chassis_body_id

    visible_rays = 0
    occluder: str | None = None
    floor_min_z = 0.02 if not ignore_floor else 0.08
    for ox, oy, oz in offsets:
        sx = tx + ox - frustum.eye_x
        sy = ty + oy - frustum.eye_y
        sz = max(floor_min_z, tz + oz) - frustum.eye_z
        dist = math.sqrt(sx * sx + sy * sy + sz * sz)
        if dist < 1e-4:
            visible_rays += 1
            continue
        vec[0], vec[1], vec[2] = sx / dist, sy / dist, sz / dist
        hit_geom[0] = -1
        t_hit = mujoco.mj_ray(
            controller.model,
            controller.data,
            pnt,
            vec,
            geomgroup,
            1,
            robot_body,
            hit_geom,
        )
        if t_hit < 0.0 or t_hit >= dist - max(0.20, target_radius + 0.08):
            visible_rays += 1
            continue
        gname = (
            mujoco.mj_id2name(controller.model, mujoco.mjtObj.mjOBJ_GEOM, int(hit_geom[0])) or ""
            if hit_geom[0] >= 0
            else ""
        )
        if own_prefixes and any(gname.startswith(p) for p in own_prefixes):
            visible_rays += 1
            continue
        if ignore_floor and (gname == "floor" or gname.startswith(("floor_", "agv_strip", "puddle_", "dock_pad_"))):
            visible_rays += 1
            continue
        if occluder is None:
            occluder = _classify_occluder(gname)

    return visible_rays / len(offsets), occluder


def _project_into_frustum(
    frustum: CameraFrustum,
    tx: float,
    ty: float,
    tz: float,
    physical_width_m: float,
) -> tuple[bool, float, float, str, str, float]:
    """Return (in_frustum, rel_yaw_deg, rel_pitch_deg, horiz_zone, vert_zone, angular_width_px)."""
    dx, dy, dz = tx - frustum.eye_x, ty - frustum.eye_y, tz - frustum.eye_z
    dist_xy = math.hypot(dx, dy)
    dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist_3d < 0.08 or dist_3d > frustum.max_range_m:
        return False, 0.0, 0.0, "center", "mid", 0.0

    rel_yaw = math.degrees(_wrap_angle(math.atan2(dy, dx) - frustum.pan_world_rad))
    abs_pitch = math.atan2(dz, max(dist_xy, 1e-4))
    rel_pitch = math.degrees(abs_pitch - frustum.tilt_rad)

    half_h = frustum.hfov_deg * 0.5
    half_v = frustum.vfov_deg * 0.5
    in_frustum = abs(rel_yaw) <= half_h + 3.0 and abs(rel_pitch) <= half_v + 5.0
    if not in_frustum:
        return False, rel_yaw, rel_pitch, "center", "mid", 0.0

    frac_h = rel_yaw / max(half_h, 1.0)
    if frac_h > 0.55:
        hzone = "far-left"
    elif frac_h > 0.18:
        hzone = "center-left"
    elif frac_h >= -0.18:
        hzone = "center"
    elif frac_h >= -0.55:
        hzone = "center-right"
    else:
        hzone = "far-right"

    frac_v = rel_pitch / max(half_v, 1.0)
    vzone = "upper" if frac_v > 0.28 else ("lower" if frac_v < -0.25 else "mid-frame")

    ang_w_deg = math.degrees(2.0 * math.atan(physical_width_m / max(2.0 * dist_3d, 0.1)))
    px_w = (ang_w_deg / max(frustum.hfov_deg, 1.0)) * frustum.image_width
    return True, rel_yaw, rel_pitch, hzone, vzone, px_w


def _recognition_tier(
    px_w: float,
    visibility: float,
    distance_m: float,
    lighting: str,
    hzone: str,
) -> str | None:
    """Compute effective VLM recognition tier ('high'/'medium'/'low'/None) from resolution, occlusion, distance, lighting."""
    eff = px_w * visibility
    if lighting == "spotlight":
        # Spotlight cone falls off sharply toward the periphery and beyond ~4m
        if distance_m > 4.2 and hzone in ("far-left", "far-right"):
            return None
        if hzone in ("far-left", "far-right") or distance_m > 3.5:
            eff *= 0.55
    if eff < 12.0:
        return None
    if eff >= 80.0 and visibility >= 0.75 and distance_m <= 2.4:
        return "high"
    if eff >= 34.0 and visibility >= 0.40 and distance_m <= 4.5:
        return "medium"
    return "low"


def _tier_select(tier: str, high: tuple[str, str, str], med: tuple[str, str, str], low: tuple[str, str, str]) -> tuple[str, str, str]:
    """Select (category, prose_appearance, short_desc) degraded realistically by recognition tier."""
    if tier == "high":
        return high
    if tier == "medium":
        return med
    return low


def _corrupt_ocr_by_res(text: str, rng: np.random.Generator, res_tier: str, visibility: float, lighting: str) -> str:
    base_p = {"high": 0.0, "medium": 0.16, "low": 0.42}[res_tier]
    if visibility < 0.7:
        base_p += 0.18
    if lighting == "spotlight":
        base_p += 0.08
    if base_p <= 0.0:
        return text
    out = []
    for ch in text:
        if ch.isalnum() and float(rng.random()) < min(0.70, base_p):
            out.append("?")
        else:
            out.append(ch)
    return "".join(out)


def load_calibrated_templates() -> dict[str, Any]:
    """Return VLM-calibrated distance bands and max object count."""
    return {
        "distance_hedges": {
            "close": "foreground",
            "mid": "midground",
            "far": "background",
        },
        "target_max_objects": 4,
    }


_BAY_STANDALONE_OPENERS: tuple[str, ...] = (
    "Grey partition walls border a reflective tiled industrial floor under overhead light.",
    "An indoor process bay stretches ahead with smooth grey walls and glossy flooring.",
    "Matte grey walls enclose an evenly lit industrial room with clear floor reflections.",
    "A lit industrial workspace opens ahead across a reflective floor.",
    "Pale grey partitions surround an indoor bay with tiled flooring.",
)

_BAY_LEAD_OPENERS: tuple[str, ...] = (
    "In a lit industrial bay, {np} stands {where}.",
    "Across a reflective tiled floor, {np} is visible {where}.",
    "An indoor process bay features {np} {where}.",
    "Between grey partition walls, {np} sits {where}.",
    "Inside an evenly lit room, {np} appears {where}.",
)

_CORRIDOR_STANDALONE_OPENERS: tuple[str, ...] = (
    "A textured yellow floor lane runs down a lit corridor between grey walls.",
    "An industrial passage with a yellow floor strip extends forward under ambient light.",
    "Grey walls line a reflective corridor marked by a yellow pathway along the floor.",
)

_CORRIDOR_LEAD_OPENERS: tuple[str, ...] = (
    "A yellow floor pathway runs down the corridor toward {np} {where}.",
    "Along a lit yellow-striped transit lane, {np} sits {where}.",
    "Down a reflective corridor with a yellow floor strip, {np} is visible {where}.",
    "Grey corridor walls frame a yellow lane strip with {np} {where}.",
)

_SPOTLIGHT_LEAD_OPENERS: tuple[str, ...] = (
    "Under a spotlight beam in a dark bay, {np} stands out {where}.",
    "A focused light beam cuts through the unlit room, lighting up {np} {where}.",
    "Against dark surroundings, the spotlight illuminates {np} {where}.",
    "Inside a dimly lit enclosed space, the beam highlights {np} {where}.",
)

_SPOTLIGHT_EMPTY_OPENERS: tuple[str, ...] = (
    "The spotlight illuminates bare grey walls and dark flooring ahead.",
    "A narrow beam of light falls across empty walls and floor in a dark bay.",
)

_EMPTY_BAY_TAILS: tuple[str, ...] = (
    "Only empty floor space and surrounding grey walls appear ahead.",
    "No equipment or obstructions stand out in the open space.",
    "Clear flooring extends forward to plain partition walls.",
)

_OCCLUSION_PHRASES: tuple[str, ...] = (
    "partially obscured by {occluder}",
    "partly blocked behind {occluder}",
    "partially hidden behind {occluder}",
)

_UNCERTAINTY_MEDIUM: tuple[str, ...] = (
    "Fine markings are softened at this distance.",
    "Small label details appear slightly soft from here.",
    "Distance softens fine surface details.",
)

_UNCERTAINTY_LOW: tuple[str, ...] = (
    "Distant objects appear indistinct, limiting fine identification.",
    "Small features further back are too blurred to resolve clearly.",
    "Low detail at this distance obscures smaller markings.",
)


def _pick(rng: np.random.Generator, items: tuple[str, ...]) -> str:
    return items[int(rng.integers(0, len(items)))]


def _dist_band(d_m: float, hedges: dict[str, str]) -> str:
    key = "close" if d_m <= 1.6 else ("mid" if d_m <= 3.6 else "far")
    return hedges.get(key, {"close": "foreground", "mid": "midground", "far": "background"}[key])


def _compact_position(obj: ObservedObject, hedges: dict[str, str]) -> str:
    band = _dist_band(obj.true_distance_m, hedges)
    side = {
        "far-left": "far-left",
        "center-left": "left",
        "center": "center",
        "center-right": "right",
        "far-right": "far-right",
    }.get(obj.position_zone, "center")
    return f"{side} {band}" if side != "center" else f"center {band}"


def _prose_where(obj: ObservedObject, hedges: dict[str, str], rng: np.random.Generator) -> str:
    band = _dist_band(obj.true_distance_m, hedges)
    z = obj.position_zone
    if z == "center":
        return _pick(rng, (f"in the {band} center", f"in the center {band}", f"near the center of the {band}"))
    if z == "center-left":
        return _pick(rng, (f"in the left {band}", f"to the left in the {band}", f"in the {band} to the left"))
    if z == "far-left":
        return _pick(rng, (f"on the far left of the {band}", f"along the left edge in the {band}"))
    if z == "center-right":
        return _pick(rng, (f"in the right {band}", f"to the right in the {band}", f"in the {band} to the right"))
    return _pick(rng, (f"on the far right of the {band}", f"along the right edge in the {band}"))


def _object_np(obj: ObservedObject, rng: np.random.Generator) -> str:
    base = _with_article(obj.appearance)
    if obj.visibility_frac < 0.85 and obj.occluded_by:
        occ = _pick(rng, _OCCLUSION_PHRASES).format(occluder=obj.occluded_by)
        return f"{base} ({occ})"
    return base


def _bullet_desc(obj: ObservedObject) -> str:
    parts = [obj.short_desc]
    if obj.visibility_frac < 0.85 and obj.occluded_by:
        parts.append(f"partially obscured by {obj.occluded_by}")
    text = ", ".join(parts)
    if obj.ocr_text:
        text += f"; OCR: {obj.ocr_text}"
    return text


def _compose_description(
    lighting: str,
    zoom: float,
    objects: list[ObservedObject],
    templates: dict[str, Any],
    *,
    is_agv_corridor: bool = False,
    rng: np.random.Generator | None = None,
) -> str:
    if lighting == "very_dark":
        return "Too dark to understand."

    r = rng if rng is not None else np.random.default_rng(0)
    hedges = templates["distance_hedges"]
    max_objs = int(templates.get("target_max_objects", 4))
    selected = objects[:max_objs]

    if not selected:
        if lighting == "spotlight":
            return _pick(r, _SPOTLIGHT_EMPTY_OPENERS)
        opener = _pick(r, _CORRIDOR_STANDALONE_OPENERS) if is_agv_corridor else _pick(r, _BAY_STANDALONE_OPENERS)
        return f"{opener} {_pick(r, _EMPTY_BAY_TAILS)}"

    parts: list[str] = []
    idx = 0

    use_lead = lighting == "spotlight" or float(r.random()) < 0.65
    if use_lead:
        o0 = selected[0]
        np0 = _object_np(o0, r)
        w0 = _prose_where(o0, hedges, r)
        pool = (
            _SPOTLIGHT_LEAD_OPENERS
            if lighting == "spotlight"
            else (_CORRIDOR_LEAD_OPENERS if is_agv_corridor else _BAY_LEAD_OPENERS)
        )
        parts.append(_pick(r, pool).format(np=np0, where=w0))
        idx = 1
    else:
        pool = _CORRIDOR_STANDALONE_OPENERS if is_agv_corridor else _BAY_STANDALONE_OPENERS
        parts.append(_pick(r, pool))

    while idx < len(selected):
        rem = len(selected) - idx
        if rem >= 2 and float(r.random()) < 0.65:
            a, b = selected[idx], selected[idx + 1]
            npa, wa = _object_np(a, r), _prose_where(a, hedges, r)
            npb, wb = _object_np(b, r), _prose_where(b, hedges, r)
            if wa == wb:
                pair_templates = (
                    f"{_cap_first(wa)}, {npa} appears alongside {npb}.",
                    f"{_cap_first(npa)} and {npb} are both visible {wa}.",
                )
            else:
                pair_templates = (
                    f"{_cap_first(npa)} is visible {wa}, while {npb} appears {wb}.",
                    f"{_cap_first(wa)}, {npa} is visible, and {npb} appears {wb}.",
                    f"Visible {wa} is {npa}, with {npb} positioned {wb}.",
                )
            parts.append(_pick(r, pair_templates))
            idx += 2
        else:
            a = selected[idx]
            npa, wa = _object_np(a, r), _prose_where(a, hedges, r)
            verb = "lies" if a.category in ("puddle", "dark patch") else "stands"
            single_templates = (
                f"{_cap_first(wa)}, {npa} is visible.",
                f"{_cap_first(npa)} {verb} {wa}.",
                f"Positioned {wa} is {npa}.",
                f"{_cap_first(wa)}, there is {npa}.",
                f"Further along, {npa} appears {wa}.",
            )
            parts.append(_pick(r, single_templates))
            idx += 1

    if zoom > 1.15:
        parts.append("Distant details at the center are magnified.")

    has_low = any(o.resolution_tier == "low" for o in selected)
    has_soft_ocr = any(o.ocr_text and "?" in o.ocr_text for o in selected)
    if has_low:
        parts.append(_pick(r, _UNCERTAINTY_LOW))
    elif has_soft_ocr:
        parts.append(_pick(r, _UNCERTAINTY_MEDIUM))

    return " ".join(parts)


def format_perception_text(description: str, objects: list[ObservedObject], templates: dict[str, Any]) -> str:
    hedges = templates["distance_hedges"]
    lines = [f"description: {description}", "objects:"]
    if not objects:
        lines.append(" - none")
    else:
        for obj in objects:
            pos = _compact_position(obj, hedges)
            lines.append(f" - {obj.category} ({pos}): {_bullet_desc(obj)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class CaptureFrameResult:
    text: str
    is_dark_unlit: bool
    occluded_error: bool
    verified_visual_assets: list[str]
    lux: float


def capture_image_with_ledger(
    controller: SimController,
    *,
    pan_deg: float = 0.0,
    tilt_deg: float = 0.0,
    zoom: float = 1.0,
    spotlight: bool = False,
) -> CaptureFrameResult:
    """Runtime zero-VLM perception returning plain-text observation + private verifier ledger metadata."""
    frustum = compute_camera_frustum(controller, pan_deg=pan_deg, tilt_deg=tilt_deg, zoom=zoom)
    rx, ry, _ = controller._true_xy_yaw()
    room_id = controller.world.room_at(rx, ry)
    room = controller.world.room_map[room_id]

    lights_on = any(
        m.room_id == room_id and m.mechanism_type == "light" and controller.mechanism_states[m.entity_id] == "on"
        for m in controller.world.mechanisms
    )
    lux = (
        SENSOR_THRESHOLDS.unlit_dark_lux
        if (room.is_dark and not spotlight and not lights_on)
        else (SENSOR_THRESHOLDS.spotlight_lux if spotlight else SENSOR_THRESHOLDS.lit_room_lux)
    )
    lighting = "very_dark" if lux < SENSOR_THRESHOLDS.dark_lux_threshold else ("spotlight" if spotlight else "adequate")
    templates = load_calibrated_templates()

    if lighting == "very_dark":
        return CaptureFrameResult(
            text="description: Too dark to understand.\nobjects:\n - none",
            is_dark_unlit=True,
            occluded_error=False,
            verified_visual_assets=[],
            lux=lux,
        )

    rng = controller._rng
    observed: list[ObservedObject] = []
    occluded_error = False
    verified_visual_assets: list[str] = []

    def _maybe_ocr(text: str, d_true: float, px_w: float, res_t: str, vis: float, min_px: float = 34.0) -> str | None:
        if res_t == "low" or d_true > frustum.ocr_max_range_m or px_w < min_px or vis < 0.45:
            return None
        return _corrupt_ocr_by_res(text, rng, res_t, vis, lighting)

    # 1. Equipment units & floor puddles (single-frame appearance only; no internal state/functioning/dimensions)
    for hz in controller.world.hazards:
        elev = controller.world.room_map[hz.room_id].elevation_z
        hz_z = elev + 0.34
        own_eq = (f"eq_{hz.hazard_id}_", f"puddle_{hz.hazard_id}")
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, hz.x, hz.y, hz_z, 0.50)
        if in_f:
            vis, occ = _raycast_visibility(
                controller, frustum, hz.x, hz.y, hz_z, target_radius=0.22, target_height=0.28, own_prefixes=own_eq
            )
            if vis > 0.15:
                d_true = math.hypot(hz.x - frustum.eye_x, hz.y - frustum.eye_y)
                res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
                if res_t is not None:
                    if hz.occluded_side == "west" and rx < hz.x - 0.15:
                        occluded_error = True
                        observed.append(
                            ObservedObject(
                                category="equipment",
                                position_zone=hzone,
                                vertical_zone=vzone,
                                true_distance_m=d_true,
                                visibility_frac=min(vis, 0.35),
                                angular_width_px=px_w,
                                resolution_tier="low",
                                appearance="partially obstructed equipment housing",
                                short_desc="housing with front blocked from this angle",
                                occluded_by="an adjacent panel",
                            )
                        )
                    else:
                        if hz.surface_finish == "bare_stainless":
                            cat, app, sdesc = _tier_select(
                                res_t,
                                ("pipe", "reflective silver horizontal pipe with flanged ends on supports", "reflective silver flanged pipe on supports"),
                                ("pipe", "reflective silver horizontal pipe on supports", "reflective silver pipe on supports"),
                                ("pipe", "bright horizontal pipe", "bright horizontal pipe"),
                            )
                        elif hz.surface_finish == "glass_cover":
                            cat, app, sdesc = _tier_select(
                                res_t,
                                ("cabinet", "grey cabinet with a transparent blue front cover over vertical bars", "grey cabinet with transparent blue front cover"),
                                ("cabinet", "grey cabinet with a blue front panel", "grey cabinet with blue front panel"),
                                ("cabinet", "dark grey rectangular cabinet", "dark grey cabinet"),
                            )
                        elif hz.fault_code == "gas_leak":
                            cat, app, sdesc = _tier_select(
                                res_t,
                                ("tank", "blue cylindrical tank with a silver top collar and circular dial", "blue cylindrical tank with collar and dial"),
                                ("tank", "blue cylindrical tank with light top rim", "blue cylindrical tank"),
                                ("cylinder", "tall blue cylindrical object", "blue cylindrical object"),
                            )
                        else:
                            cat, app, sdesc = _tier_select(
                                res_t,
                                ("equipment", "blue horizontal cylinder on a grey base with a yellow tag plate", "blue cylinder on grey base with yellow plate"),
                                ("equipment", "blue cylindrical unit resting on a grey base", "blue cylindrical unit on grey base"),
                                ("equipment", "blue cylindrical object on a dark base", "blue cylindrical object"),
                            )
                        observed.append(
                            ObservedObject(
                                category=cat,
                                position_zone=hzone,
                                vertical_zone=vzone,
                                true_distance_m=d_true,
                                visibility_frac=vis,
                                angular_width_px=px_w,
                                resolution_tier=res_t,
                                appearance=app,
                                short_desc=sdesc,
                                ocr_text=_maybe_ocr(hz.asset_id, d_true, px_w, res_t, vis),
                                occluded_by=occ,
                            )
                        )
                        if hz.occluded_side != "none" and hz.asset_id not in verified_visual_assets:
                            verified_visual_assets.append(hz.asset_id)

        if hz.has_puddle:
            pz = elev + 0.02
            px_t, py_t = hz.x, hz.y
            if math.hypot(px_t - frustum.eye_x, py_t - frustum.eye_y) < 0.35 and hz.room_id == room_id:
                px_t = frustum.eye_x + 0.42 * math.cos(frustum.pan_world_rad)
                py_t = frustum.eye_y + 0.42 * math.sin(frustum.pan_world_rad)
            p_in, _, _, phz, pvz, p_px = _project_into_frustum(frustum, px_t, py_t, pz, 0.92)
            if p_in:
                p_vis, p_occ = _raycast_visibility(
                    controller,
                    frustum,
                    px_t,
                    py_t,
                    pz + 0.04,
                    target_radius=0.35,
                    target_height=0.04,
                    own_prefixes=own_eq,
                    ignore_floor=True,
                )
                if p_vis > 0.15:
                    d_p = math.hypot(px_t - frustum.eye_x, py_t - frustum.eye_y)
                    p_tier = _recognition_tier(p_px, p_vis, d_p, lighting, phz)
                    if p_tier is not None:
                        if hz.asset_id not in verified_visual_assets:
                            verified_visual_assets.append(hz.asset_id)
                        cat, app, sdesc = _tier_select(
                            p_tier,
                            ("puddle", "dark reflective puddle pooling on the floor", "dark reflective puddle on floor"),
                            ("puddle", "dark circular puddle on the floor", "dark puddle on floor"),
                            ("dark patch", "dark reflective patch on the floor", "dark patch on floor"),
                        )
                        observed.append(
                            ObservedObject(
                                category=cat,
                                position_zone=phz,
                                vertical_zone=pvz,
                                true_distance_m=d_p,
                                visibility_frac=p_vis,
                                angular_width_px=p_px,
                                resolution_tier=p_tier,
                                appearance=app,
                                short_desc=sdesc,
                                occluded_by=p_occ,
                            )
                        )

    # 2. Familiar controls (valve, cabinet/breaker, exhaust fan, panel — visual appearance only, NO hidden functioning!)
    for mech in controller.world.mechanisms:
        mz = controller.world.room_map[mech.room_id].elevation_z + 0.45
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, mech.x, mech.y, mz, 0.34)
        if not in_f:
            continue
        own_m = (f"mech_{mech.entity_id}", f"geom_{mech.entity_id}")
        vis, occ = _raycast_visibility(
            controller, frustum, mech.x, mech.y, mz, target_radius=0.14, target_height=0.22, own_prefixes=own_m
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(mech.x - frustum.eye_x, mech.y - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        if mech.mechanism_type == "valve":
            cat, app, sdesc = _tier_select(
                res_t,
                ("valve", "grey vertical pipe topped with a red circular handwheel", "grey pipe stem with red handwheel"),
                ("valve", "vertical post with a red wheel on top", "vertical post with red wheel"),
                ("post", "vertical grey post with a red top", "grey post with red top"),
            )
        elif mech.mechanism_type == "breaker":
            cat, app, sdesc = _tier_select(
                res_t,
                ("breaker cabinet", "red pedestal cabinet with a yellow front handle", "red pedestal cabinet with yellow handle"),
                ("cabinet", "red control box with a yellow front fixture on a stand", "red box with yellow fixture on stand"),
                ("red cabinet", "red rectangular enclosure", "red rectangular enclosure"),
            )
        elif mech.mechanism_type == "exhaust_fan":
            cat, app, sdesc = _tier_select(
                res_t,
                ("exhaust fan", "shrouded blue circular fan with dark blades on a stand", "blue circular fan on stand"),
                ("exhaust fan", "blue circular ventilation unit on a stand", "blue circular fan unit"),
                ("blue fixture", "round blue fixture on a dark stand", "round blue fixture"),
            )
        else:
            cat, app, sdesc = _tier_select(
                res_t,
                ("control panel", "yellow wall-style control box mounted on a dark post", "yellow panel on dark post"),
                ("control panel", "yellow rectangular panel on a post", "yellow panel on post"),
                ("yellow panel", "yellow rectangular fixture", "yellow fixture"),
            )

        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                ocr_text=_maybe_ocr(mech.placard_text, d_true, px_w, res_t, vis, min_px=30.0),
                occluded_by=occ,
            )
        )

    # 3. Barrier doors (physical blocking vs raised opening is directly visible in a single frame)
    for door in controller.world.doorways:
        if not (door.motorized and door.door_id):
            continue
        dz = door.z_base + 0.55
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, door.x, door.y, dz, door.width)
        if not in_f:
            continue
        vis, occ = _raycast_visibility(
            controller,
            frustum,
            door.x,
            door.y,
            dz,
            target_radius=0.30,
            target_height=0.40,
            own_prefixes=(f"geom_{door.door_id}",),
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(door.x - frustum.eye_x, door.y - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        dstate = controller.door_states.get(door.door_id, "closed")
        if dstate == "closed":
            cat, app, sdesc = _tier_select(
                res_t,
                ("door", "blue barrier door lowered across the doorway", "blue barrier door lowered across doorway"),
                ("door", "blue door blocking the passage", "blue door blocking passage"),
                ("barrier", "blue rectangular barrier across the opening", "blue barrier across opening"),
            )
        else:
            cat, app, sdesc = _tier_select(
                res_t,
                ("doorway", "open doorway with the blue door raised overhead", "open doorway, blue door raised overhead"),
                ("doorway", "open passage with a raised blue panel above", "open passage, blue panel raised"),
                ("doorway", "open passage between walls", "open passage"),
            )
        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                ocr_text=_maybe_ocr(door.door_id, d_true, px_w, res_t, vis, min_px=46.0),
                occluded_by=occ,
            )
        )

    # 4. Humans & AGVs (static frame only — NO motion/direction/speed estimates!)
    for ent in controller.npcs.entities:
        ez = controller.world.room_map[controller.world.room_at(ent.x, ent.y)].elevation_z + (0.30 if ent.kind == "agv" else 0.72)
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, ent.x, ent.y, ez, 0.58)
        if not in_f:
            continue
        own_npc = ("agv_", "geom_agv") if ent.kind == "agv" else ("tech_", "geom_tech")
        vis, occ = _raycast_visibility(
            controller, frustum, ent.x, ent.y, ez, target_radius=0.22, target_height=0.35, own_prefixes=own_npc
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(ent.x - frustum.eye_x, ent.y - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        if ent.kind == "agv":
            cat, app, sdesc = _tier_select(
                res_t,
                ("AGV", "yellow flatbed AGV with an orange top beacon", "yellow flatbed AGV with orange beacon"),
                ("AGV", "yellow flatbed AGV cart", "yellow AGV cart"),
                ("yellow cart", "yellow boxy cart in the lane", "yellow boxy cart"),
            )
        else:
            cat, app, sdesc = _tier_select(
                res_t,
                ("human", "person wearing a high-visibility vest and yellow hard hat", "person in high-vis vest and hard hat"),
                ("human", "person in a bright vest and hard hat", "person in safety vest and hard hat"),
                ("human", "human figure in bright workwear", "human figure"),
            )
        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                occluded_by=occ,
            )
        )

    # 5. Racks, columns, pillars & floor crates
    for obs_st in controller.world.static_obstacles:
        oz = (obs_st.z_base or controller.world.room_map[obs_st.room_id].elevation_z) + obs_st.height * 0.5
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, obs_st.x, obs_st.y, oz, obs_st.half_x * 2.0)
        if not in_f:
            continue
        vis, occ = _raycast_visibility(
            controller,
            frustum,
            obs_st.x,
            obs_st.y,
            oz,
            target_radius=obs_st.half_x * 0.8,
            target_height=obs_st.height * 0.4,
            own_prefixes=(f"static_{obs_st.obstacle_id}",),
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(obs_st.x - frustum.eye_x, obs_st.y - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        if obs_st.shape == "cylinder":
            if "rock" in obs_st.label:
                cat, app, sdesc = _tier_select(
                    res_t,
                    ("rock pillar", "dark cylindrical rock pillar", "dark cylindrical rock pillar"),
                    ("pillar", "dark cylindrical pillar", "dark cylindrical pillar"),
                    ("pillar", "dark vertical column", "dark vertical column"),
                )
            else:
                cat, app, sdesc = _tier_select(
                    res_t,
                    ("column", "grey cylindrical support column", "grey cylindrical column"),
                    ("column", "grey vertical column", "grey vertical column"),
                    ("column", "grey vertical pillar", "grey pillar"),
                )
        else:
            cat, app, sdesc = _tier_select(
                res_t,
                ("rack", "dark grey storage rack", "dark grey storage rack"),
                ("rack", "dark grey industrial rack", "dark grey rack"),
                ("dark block", "dark rectangular rack or cabinet", "dark rectangular block"),
            )
        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                occluded_by=occ,
                salience=0.85,
            )
        )

    for deb in controller.world.debris:
        bx, by, bz = controller.debris_xyz(deb.debris_id, deb.x, deb.y, deb.height * 0.5)
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, bx, by, bz, deb.half_size * 2.0)
        if not in_f:
            continue
        vis, occ = _raycast_visibility(
            controller,
            frustum,
            bx,
            by,
            bz,
            target_radius=deb.half_size * 0.7,
            target_height=deb.height * 0.4,
            own_prefixes=(f"geom_{deb.debris_id}", f"stripe_{deb.debris_id}"),
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(bx - frustum.eye_x, by - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        cat, app, sdesc = _tier_select(
            res_t,
            ("crate", "bright orange floor crate", "orange floor crate"),
            ("crate", "orange rectangular crate on the floor", "orange crate"),
            ("orange box", "orange rectangular object", "orange box"),
        )
        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                occluded_by=occ,
            )
        )

    # 6. Charging docks & ramps
    for dk in controller.world.docks:
        dz = controller.world.room_map[dk.room_id].elevation_z + 0.20
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, dk.x, dk.y, dz, 0.72)
        if not in_f:
            continue
        vis, occ = _raycast_visibility(
            controller,
            frustum,
            dk.x,
            dk.y,
            dz,
            target_radius=0.22,
            target_height=0.25,
            own_prefixes=(f"dock_pad_{dk.dock_id}", f"dock_post_{dk.dock_id}"),
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(dk.x - frustum.eye_x, dk.y - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        cat, app, sdesc = _tier_select(
            res_t,
            ("charging dock", "dark docking post on a bright green floor pad", "dark docking post on green pad"),
            ("charging dock", "dark block on a green floor platform", "dark block on green platform"),
            ("green pad", "bright green floor platform with a dark post", "green floor pad with dark post"),
        )
        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                ocr_text=_maybe_ocr(dk.dock_id, d_true, px_w, res_t, vis, min_px=46.0),
                occluded_by=occ,
            )
        )

    for surf in controller.world.floor_surfaces:
        if not surf.is_ramp:
            continue
        in_f, _, _, hzone, vzone, px_w = _project_into_frustum(frustum, surf.x, surf.y, surf.z + 0.14, surf.half_y * 2.0)
        if not in_f:
            continue
        vis, occ = _raycast_visibility(
            controller,
            frustum,
            surf.x,
            surf.y,
            surf.z + 0.18,
            target_radius=0.35,
            target_height=0.18,
            own_prefixes=("floor_", "ramp_"),
            ignore_floor=True,
        )
        if vis <= 0.15:
            continue
        d_true = math.hypot(surf.x - frustum.eye_x, surf.y - frustum.eye_y)
        res_t = _recognition_tier(px_w, vis, d_true, lighting, hzone)
        if res_t is None:
            continue
        cat, app, sdesc = _tier_select(
            res_t,
            ("ramp", "sloped metallic ramp flanked by side walls", "sloped metallic ramp with side walls"),
            ("ramp", "sloped walkway between angled walls", "sloped walkway"),
            ("ramp", "inclined grey floor surface", "inclined floor surface"),
        )
        observed.append(
            ObservedObject(
                category=cat,
                position_zone=hzone,
                vertical_zone=vzone,
                true_distance_m=d_true,
                visibility_frac=vis,
                angular_width_px=px_w,
                resolution_tier=res_t,
                appearance=app,
                short_desc=sdesc,
                occluded_by=occ,
            )
        )

    observed.sort(key=lambda o: (o.true_distance_m / max(o.salience, 0.1)))
    description = _compose_description(
        lighting,
        frustum.zoom,
        observed,
        templates,
        is_agv_corridor=bool(room.is_agv_lane),
        rng=rng,
    )
    return CaptureFrameResult(
        text=format_perception_text(description, observed, templates),
        is_dark_unlit=False,
        occluded_error=occluded_error,
        verified_visual_assets=verified_visual_assets,
        lux=lux,
    )
