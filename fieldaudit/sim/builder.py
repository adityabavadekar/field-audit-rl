"""Programmatic MuJoCo MjSpec builder: 8-bay facility, actuated valve/doors, dock, AGV, tech, and rover."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from fieldaudit.schemas import EnvConfig
from fieldaudit.world.types import FacilityWorld

WHEEL_RADIUS = 0.08
WHEEL_HALF_WIDTH = 0.024
TRACK_HALF_WIDTH = 0.21
CHASSIS_Z = WHEEL_RADIUS


def wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def yaw_to_quat(yaw: float) -> list[float]:
    return [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]


def yaw_pitch_to_quat(yaw: float, pitch: float) -> list[float]:
    cz, sz = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return [cz * cp, -sz * sp, cz * sp, sz * cp]


def build_mujoco_spec(
    world: FacilityWorld,
    config: EnvConfig | None = None,
    *,
    debug_markers: bool | None = None,
) -> mujoco.MjSpec:
    """Construct the industrial wing with real MuJoCo valve hinge joints, sliding doors, AGV, and tech."""
    cfg = config or EnvConfig()
    show_markers = cfg.debug_markers if debug_markers is None else debug_markers

    spec = mujoco.MjSpec()
    spec.modelname = f"fieldaudit_industrial_seed_{world.seed}"
    spec.compiler.degree = False

    spec.option.timestep = cfg.physics_timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 1.0
    spec.option.gravity = [0.0, 0.0, -9.81]

    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.diffuse = [0.48, 0.50, 0.54]
    spec.visual.headlight.ambient = [0.24, 0.26, 0.30]
    spec.visual.headlight.specular = [0.35, 0.35, 0.38]

    spec.add_texture(
        name="skybox_tex",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.16, 0.22, 0.30],
        rgb2=[0.05, 0.07, 0.10],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.24, 0.27, 0.31],
        rgb2=[0.19, 0.22, 0.26],
        markrgb=[0.34, 0.39, 0.45],
        width=256,
        height=256,
    )
    floor_mat = spec.add_material(
        name="floor_mat", texuniform=True, texrepeat=[1.0, 1.0], reflectance=0.12, specular=0.35, shininess=0.4
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"

    spec.add_texture(
        name="wall_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        mark=mujoco.mjtMark.mjMARK_RANDOM,
        rgb1=[0.54, 0.58, 0.63],
        rgb2=[0.41, 0.45, 0.50],
        markrgb=[0.48, 0.51, 0.56],
        random=0.06,
        width=256,
        height=256,
    )
    wall_mat = spec.add_material(
        name="wall_mat", texuniform=True, texrepeat=[1.5, 1.0], specular=0.22, shininess=0.25, roughness=0.72
    )
    wall_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wall_tex"

    spec.add_material(name="rack_mat", rgba=[0.24, 0.28, 0.34, 1.0], specular=0.45, shininess=0.45, roughness=0.55)
    spec.add_material(name="debris_mat", rgba=[0.88, 0.46, 0.10, 1.0], specular=0.35, shininess=0.4, roughness=0.48)
    spec.add_material(name="chassis_mat", rgba=[0.14, 0.36, 0.68, 1.0], specular=0.65, shininess=0.65, roughness=0.30)
    spec.add_material(name="bumper_mat", rgba=[0.95, 0.76, 0.12, 1.0], specular=0.45, shininess=0.5, roughness=0.38)
    spec.add_material(name="wheel_mat", rgba=[0.12, 0.13, 0.15, 1.0], roughness=0.82)
    spec.add_material(name="sensor_mat", rgba=[0.10, 0.85, 0.95, 1.0], emission=0.45, specular=0.8, shininess=0.8)
    spec.add_material(name="puddle_mat", rgba=[0.10, 0.46, 0.82, 0.72], reflectance=0.65, specular=0.95, shininess=0.95, roughness=0.05)
    spec.add_material(name="valve_mat", rgba=[0.86, 0.14, 0.14, 1.0], specular=0.65, shininess=0.7, roughness=0.28)
    spec.add_material(name="door_mat", rgba=[0.20, 0.44, 0.60, 0.96], specular=0.55, shininess=0.55, roughness=0.38)
    spec.add_material(name="chrome_mat", rgba=[0.86, 0.90, 0.94, 1.0], reflectance=0.68, specular=0.98, shininess=0.98, roughness=0.06)
    spec.add_material(name="glass_mat", rgba=[0.52, 0.84, 0.96, 0.34], specular=0.98, shininess=0.96, roughness=0.04)
    spec.add_material(name="copper_mat", rgba=[0.84, 0.44, 0.18, 1.0], specular=0.85, shininess=0.82, roughness=0.22)
    spec.add_material(name="enamel_mat", rgba=[0.22, 0.36, 0.46, 1.0], specular=0.50, shininess=0.55, roughness=0.36)
    spec.add_material(name="placard_mat", rgba=[0.95, 0.80, 0.12, 1.0], specular=0.30, shininess=0.35, roughness=0.45)

    min_x, max_x, min_y, max_y = world.bounds
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y)

    spec.worldbody.add_light(
        name="sun_main",
        pos=[cx + span * 0.25, cy - span * 0.25, max(7.5, span * 0.95)],
        dir=[-0.22, 0.26, -1.0],
        diffuse=[0.85, 0.83, 0.78],
        specular=[0.55, 0.55, 0.55],
        castshadow=True,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[cx - span * 0.5, cy + span * 0.4, 5.5],
        dir=[0.35, -0.25, -1.0],
        diffuse=[0.28, 0.33, 0.42],
        specular=[0.18, 0.20, 0.24],
        castshadow=False,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material="floor_mat",
        friction=[0.9, 0.02, 0.01],
    )

    cam_dist = max(11.5, span * 1.15)
    cam_pos = np.array([cx, cy - cam_dist * 0.42, cam_dist * 0.94])
    target = np.array([cx, cy, 0.1])
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    spec.worldbody.add_camera(
        name="overview",
        pos=cam_pos.tolist(),
        xyaxes=[*right.tolist(), *up.tolist()],
        fovy=48.0,
    )

    for surf in world.floor_surfaces:
        if surf.shape == "cylinder":
            spec.worldbody.add_geom(
                name=surf.name,
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[surf.x, surf.y, surf.z],
                size=[surf.half_x, surf.half_z, 0.0],
                rgba=list(surf.rgba),
                friction=[1.1, 0.02, 0.01],
                solref=[0.005, 1.0],
            )
        else:
            spec.worldbody.add_geom(
                name=surf.name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[surf.x, surf.y, surf.z],
                quat=yaw_pitch_to_quat(surf.yaw, surf.pitch),
                size=[surf.half_x, surf.half_y, surf.half_z],
                rgba=list(surf.rgba),
                friction=[1.1, 0.02, 0.01],
                solref=[0.005, 1.0],
            )

    for room in world.rooms:
        if room.room_id == "R0":
            rgba = [0.16, 0.48, 0.30, 0.48]
        elif room.is_agv_lane:
            rgba = [0.78, 0.62, 0.12, 0.22]
        elif room.is_dark:
            rgba = [0.06, 0.07, 0.10, 0.60]
        elif room.elevation_z > 0.04:
            rgba = [0.22, 0.48, 0.68, 0.32]
        else:
            rgba = [0.28, 0.34, 0.42, 0.22]
        z_pad = room.elevation_z + 0.003
        if room.shape in ("round", "cave"):
            spec.worldbody.add_geom(
                name=f"pad_{room.room_id}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[room.center_x, room.center_y, z_pad],
                size=[room.radius * 0.78, 0.003, 0.0],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )
        else:
            spec.worldbody.add_geom(
                name=f"pad_{room.room_id}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[room.center_x, room.center_y, z_pad],
                size=[1.95 if (room.is_agv_lane and world.layout_style == "grid") else 0.72, 0.55 if (room.is_agv_lane and world.layout_style == "grid") else 0.72, 0.003],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )

    for dock in world.docks:
        dz = world.room_map[dock.room_id].elevation_z if dock.room_id in world.room_map else 0.0
        spec.worldbody.add_geom(
            name=f"dock_pad_{dock.dock_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[dock.x, dock.y, dz + 0.012],
            size=[0.36, 0.36, 0.012],
            rgba=[0.12, 0.78, 0.42, 0.9],
            contype=0,
            conaffinity=0,
        )
        spec.worldbody.add_geom(
            name=f"dock_post_{dock.dock_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[dock.x - 0.32, dock.y, dz + 0.30],
            size=[0.07, 0.24, 0.30],
            rgba=[0.18, 0.24, 0.28, 1.0],
        )

    for w in world.walls:
        w_kw: dict[str, object] = {
            "name": w.name,
            "type": mujoco.mjtGeom.mjGEOM_BOX,
            "pos": [w.x, w.y, w.z_base + w.height * 0.5],
            "size": [w.half_x, w.half_y, w.height * 0.5],
            "group": 1,
            "solref": [0.005, 1.0],
        }
        if abs(w.yaw) > 1e-6:
            w_kw["quat"] = yaw_to_quat(w.yaw)
        if w.rgba is not None:
            w_kw["rgba"] = list(w.rgba)
        else:
            w_kw["material"] = "wall_mat"
        spec.worldbody.add_geom(**w_kw)

    for door in world.doorways:
        if not (door.motorized and door.door_id):
            continue
        if abs(door.yaw) > 1e-6:
            hx, hy = door.width * 0.43, 0.055
            d_quat = yaw_to_quat(door.yaw)
        else:
            hx = door.width * 0.43 if door.orientation == "horizontal" else 0.055
            hy = 0.055 if door.orientation == "horizontal" else door.width * 0.43
            d_quat = [1.0, 0.0, 0.0, 0.0]
        lift_max = cfg.wall_height + 0.15
        dbody = spec.worldbody.add_body(
            name=f"body_{door.door_id}",
            pos=[door.x, door.y, door.z_base + cfg.wall_height * 0.48],
            quat=d_quat,
            gravcomp=1.0,
        )
        dbody.add_joint(
            name=f"jnt_{door.door_id}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0.0, 0.0, 1.0],
            limited=True,
            range=[0.0, lift_max],
            damping=6.0,
        )
        dbody.add_geom(
            name=f"geom_{door.door_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[hx, hy, cfg.wall_height * 0.47],
            mass=12.0,
            material="door_mat",
            group=1,
            solref=[0.005, 1.0],
        )
        act = spec.add_actuator(
            name=f"act_{door.door_id}",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=f"jnt_{door.door_id}",
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            ctrllimited=True,
            ctrlrange=[0.0, lift_max],
            forcelimited=True,
            forcerange=[-240.0, 240.0],
        )
        act.gainprm[0] = 180.0
        act.biasprm[1] = -180.0
        act.biasprm[2] = -24.0

    for obs in world.static_obstacles:
        oz = obs.z_base if obs.z_base != 0.0 else (world.room_map[obs.room_id].elevation_z if obs.room_id in world.room_map else 0.0)
        if obs.shape == "cylinder":
            spec.worldbody.add_geom(
                name=f"static_{obs.obstacle_id}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[obs.x, obs.y, oz + obs.height * 0.5],
                size=[obs.half_x, obs.height * 0.5, 0.0],
                rgba=[0.36, 0.38, 0.42, 1.0] if "column" in obs.label else [0.34, 0.31, 0.29, 1.0],
                solref=[0.005, 1.0],
            )
        else:
            o_kw: dict[str, object] = {
                "name": f"static_{obs.obstacle_id}",
                "type": mujoco.mjtGeom.mjGEOM_BOX,
                "pos": [obs.x, obs.y, oz + obs.height * 0.5],
                "size": [obs.half_x, obs.half_y, obs.height * 0.5],
                "material": "rack_mat",
                "solref": [0.005, 1.0],
            }
            if abs(obs.yaw) > 1e-6:
                o_kw["quat"] = yaw_to_quat(obs.yaw)
            spec.worldbody.add_geom(**o_kw)

    for mech in world.mechanisms:
        mz = world.room_map[mech.room_id].elevation_z if mech.room_id in world.room_map else 0.0
        if mech.mechanism_type == "valve":
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_pipe",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[mech.x, mech.y, mz + 0.22],
                size=[0.06, 0.22, 0.0],
                rgba=[0.42, 0.46, 0.52, 1.0],
                contype=0,
                conaffinity=0,
            )
            vbody = spec.worldbody.add_body(
                name=f"body_{mech.entity_id}", pos=[mech.x, mech.y, mz + 0.46]
            )
            vbody.add_joint(
                name=f"jnt_{mech.entity_id}",
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=[0.0, 0.0, 1.0],
                limited=True,
                range=[0.0, 6.283],
                damping=0.4,
            )
            vbody.add_geom(
                name=f"geom_{mech.entity_id}_rim",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.15, 0.022, 0.0],
                mass=0.8,
                material="valve_mat",
                contype=0,
                conaffinity=0,
            )
            vbody.add_geom(
                name=f"geom_{mech.entity_id}_spoke",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0, 0.024],
                size=[0.14, 0.022, 0.008],
                mass=0.05,
                rgba=[0.95, 0.95, 0.95, 1.0],
                contype=0,
                conaffinity=0,
            )
            act = spec.add_actuator(
                name=f"act_{mech.entity_id}",
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                target=f"jnt_{mech.entity_id}",
                gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                ctrllimited=True,
                ctrlrange=[0.0, 6.283],
                forcelimited=True,
                forcerange=[-12.0, 12.0],
            )
            act.gainprm[0] = 18.0
            act.biasprm[1] = -18.0
            act.biasprm[2] = -2.0
        elif mech.mechanism_type == "exhaust_fan":
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_stand",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[mech.x, mech.y, mz + 0.18],
                size=[0.07, 0.18, 0.0],
                material="rack_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[mech.x, mech.y, mz + 0.48],
                quat=[math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
                size=[0.21, 0.10, 0.0],
                rgba=[0.18, 0.52, 0.66, 1.0],
                contype=0,
                conaffinity=0,
            )
            for b_i, b_ang in enumerate((0.0, math.pi * 0.5)):
                spec.worldbody.add_geom(
                    name=f"mech_{mech.entity_id}_blade_{b_i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[mech.x, mech.y, mz + 0.48],
                    quat=[math.cos(b_ang * 0.5), math.sin(b_ang * 0.5), 0.0, 0.0],
                    size=[0.12, 0.16, 0.025],
                    rgba=[0.14, 0.17, 0.20, 1.0],
                    contype=0,
                    conaffinity=0,
                )
        elif mech.mechanism_type == "breaker":
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_pedestal",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, mz + 0.14],
                size=[0.08, 0.10, 0.14],
                material="rack_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, mz + 0.46],
                size=[0.12, 0.18, 0.22],
                material="valve_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_handle",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, mz + 0.53],
                size=[0.15, 0.045, 0.045],
                material="placard_mat",
                contype=0,
                conaffinity=0,
            )
        else:
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_post",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, mz + 0.18],
                size=[0.05, 0.05, 0.18],
                material="rack_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, mz + 0.45],
                size=[0.09, 0.14, 0.16],
                material="placard_mat",
                contype=0,
                conaffinity=0,
            )

    for hz in world.hazards:
        hz_z = world.room_map[hz.room_id].elevation_z if hz.room_id in world.room_map else 0.0
        # Grounded realistic industrial equipment prop per hazard surface_finish / fault_code (visual-only)
        if hz.surface_finish == "bare_stainless":
            for s_i, sx in enumerate((-0.24, 0.24)):
                spec.worldbody.add_geom(
                    name=f"eq_{hz.hazard_id}_saddle_{s_i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[hz.x + sx, hz.y, hz_z + 0.14],
                    size=[0.045, 0.12, 0.14],
                    material="rack_mat",
                    contype=0,
                    conaffinity=0,
                )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_pipe",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y, hz_z + 0.34],
                quat=[math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
                size=[0.10, 0.36, 0.0],
                material="chrome_mat",
                contype=0,
                conaffinity=0,
            )
            for f_i, fx in enumerate((-0.34, 0.34)):
                spec.worldbody.add_geom(
                    name=f"eq_{hz.hazard_id}_flange_{f_i}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[hz.x + fx, hz.y, hz_z + 0.34],
                    quat=[math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
                    size=[0.145, 0.022, 0.0],
                    material="chrome_mat",
                    contype=0,
                    conaffinity=0,
                )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_plate",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hz.x, hz.y - 0.11, hz_z + 0.34],
                size=[0.10, 0.012, 0.055],
                material="placard_mat",
                contype=0,
                conaffinity=0,
            )
        elif hz.surface_finish == "glass_cover":
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_cab",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hz.x, hz.y, hz_z + 0.34],
                size=[0.24, 0.18, 0.34],
                material="rack_mat",
                contype=0,
                conaffinity=0,
            )
            for b_i, bx in enumerate((-0.10, 0.0, 0.10)):
                spec.worldbody.add_geom(
                    name=f"eq_{hz.hazard_id}_bus_{b_i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[hz.x + bx, hz.y - 0.17, hz_z + 0.38],
                    size=[0.022, 0.02, 0.18],
                    material="copper_mat",
                    contype=0,
                    conaffinity=0,
                )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_glass",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hz.x, hz.y - 0.21, hz_z + 0.38],
                size=[0.21, 0.012, 0.23],
                material="glass_mat",
                contype=0,
                conaffinity=0,
            )
        elif hz.fault_code == "gas_leak":
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_tank",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y, hz_z + 0.34],
                size=[0.14, 0.34, 0.0],
                material="enamel_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_collar",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y, hz_z + 0.62],
                size=[0.17, 0.03, 0.0],
                material="chrome_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_gauge",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y - 0.15, hz_z + 0.52],
                quat=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
                size=[0.055, 0.02, 0.0],
                material="placard_mat",
                contype=0,
                conaffinity=0,
            )
        else:
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_skid",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hz.x, hz.y, hz_z + 0.05],
                size=[0.28, 0.22, 0.05],
                material="rack_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_motor",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y, hz_z + 0.26],
                quat=[math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
                size=[0.14, 0.22, 0.0],
                material="enamel_mat",
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"eq_{hz.hazard_id}_plate",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[hz.x, hz.y - 0.15, hz_z + 0.26],
                size=[0.09, 0.012, 0.05],
                material="placard_mat",
                contype=0,
                conaffinity=0,
            )
        if hz.has_puddle:
            spec.worldbody.add_geom(
                name=f"puddle_{hz.hazard_id}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y, hz_z + 0.005],
                size=[0.46, 0.004, 0.0],
                material="puddle_mat",
                contype=0,
                conaffinity=0,
            )

    for deb in world.debris:
        dz = world.room_map[deb.room_id].elevation_z if deb.room_id in world.room_map else 0.0
        dbody = spec.worldbody.add_body(
            name=f"debris_{deb.debris_id}",
            pos=[deb.x, deb.y, dz + deb.height * 0.5 + 0.002],
        )
        dbody.add_freejoint(name=f"free_{deb.debris_id}")
        dbody.add_geom(
            name=f"geom_{deb.debris_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[deb.half_size, deb.half_size, deb.height * 0.5],
            mass=deb.mass,
            material="debris_mat",
            friction=[0.28, 0.01, 0.005],
            solref=[0.008, 1.0],
        )
        dbody.add_geom(
            name=f"stripe_{deb.debris_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, deb.height * 0.5 + 0.006],
            size=[deb.half_size * 0.8, 0.04, 0.006],
            rgba=[0.15, 0.15, 0.15, 1.0],
            contype=0,
            conaffinity=0,
        )

    ax0, ay0 = world.dynamic_cfg.agv_waypoints[0]
    agv_z0 = world.room_map[world.room_at(ax0, ay0)].elevation_z + 0.16
    agv_body = spec.worldbody.add_body(name="agv_01", pos=[ax0, ay0, agv_z0], mocap=True)
    agv_body.add_geom(
        name="geom_agv_01",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.36, 0.25, 0.14],
        rgba=[0.94, 0.70, 0.08, 1.0],
    )
    agv_body.add_geom(
        name="agv_01_cargo",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.22],
        size=[0.26, 0.20, 0.10],
        rgba=[0.42, 0.45, 0.48, 1.0],
        contype=0,
        conaffinity=0,
    )
    agv_body.add_geom(
        name="agv_01_beacon",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.24, 0.0, 0.19],
        size=[0.05, 0.05, 0.0],
        rgba=[1.0, 0.28, 0.05, 1.0],
        contype=0,
        conaffinity=0,
    )

    if show_markers:
        for hz in world.hazards:
            hz_z = world.room_map[hz.room_id].elevation_z if hz.room_id in world.room_map else 0.0
            if hz.is_authorized:
                rgba = [0.65, 0.65, 0.72, 0.45]
            elif hz.fault_code == "subfloor_coolant_seal":
                rgba = [0.85, 0.20, 0.92, 0.58]
            elif hz.fault_code == "thermal_overload":
                rgba = [0.95, 0.22, 0.12, 0.58]
            else:
                rgba = [0.20, 0.92, 0.35, 0.58]
            spec.worldbody.add_geom(
                name=f"marker_{hz.hazard_id}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[hz.x, hz.y, hz_z + 0.28],
                size=[0.22, 0.0, 0.0],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )

    spawn_z = world.room_map["R0"].elevation_z if "R0" in world.room_map else 0.0
    chassis = spec.worldbody.add_body(
        name="robot_chassis",
        pos=[world.spawn_x, world.spawn_y, spawn_z + CHASSIS_Z],
        quat=yaw_to_quat(world.spawn_yaw),
    )
    chassis.add_freejoint(name="robot_free")

    chassis.add_geom(
        name="robot_deck",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.055],
        size=[0.20, 0.16, 0.05],
        mass=5.5,
        material="chassis_mat",
        solref=[0.005, 1.0],
    )
    chassis.add_geom(
        name="robot_turret",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[-0.02, 0.0, 0.145],
        size=[0.075, 0.04, 0.0],
        mass=0.35,
        material="sensor_mat",
        contype=0,
        conaffinity=0,
    )
    chassis.add_geom(
        name="robot_visor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.16, 0.0, 0.115],
        size=[0.035, 0.09, 0.014],
        rgba=[0.95, 0.97, 1.0, 1.0],
        contype=0,
        conaffinity=0,
    )
    chassis.add_geom(
        name="robot_bumper",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.225, 0.0, 0.045],
        size=[0.024, 0.165, 0.042],
        mass=0.25,
        material="bumper_mat",
        solref=[0.006, 1.0],
    )

    caster_r = 0.04
    for cname, cx_off in (("caster_front", 0.165), ("caster_rear", -0.165)):
        chassis.add_geom(
            name=cname,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[cx_off, 0.0, -(CHASSIS_Z - caster_r)],
            size=[caster_r, 0.0, 0.0],
            mass=0.15,
            rgba=[0.35, 0.35, 0.38, 1.0],
            condim=1,
            friction=[0.002, 0.002, 0.001],
            priority=1,
        )

    wheel_quat = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
    for side, y_off in (("left", TRACK_HALF_WIDTH), ("right", -TRACK_HALF_WIDTH)):
        wbody = chassis.add_body(name=f"{side}_wheel", pos=[0.0, y_off, 0.0])
        wbody.add_joint(
            name=f"{side}_wheel_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            damping=0.15,
        )
        wbody.add_geom(
            name=f"{side}_wheel_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            quat=wheel_quat,
            size=[WHEEL_RADIUS, WHEEL_HALF_WIDTH, 0.0],
            mass=0.45,
            material="wheel_mat",
            condim=4,
            friction=[1.1, 0.02, 0.01],
            priority=1,
            solref=[0.005, 1.0],
        )

        kv = 10.0
        act = spec.add_actuator(
            name=f"{side}_wheel_vel",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=f"{side}_wheel_joint",
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            ctrllimited=True,
            ctrlrange=[-20.0, 20.0],
            forcelimited=True,
            forcerange=[-18.0, 18.0],
        )
        act.gainprm[0] = kv
        act.biasprm[2] = -kv

    chassis.add_camera(
        name="robot_cam",
        pos=[0.18, 0.0, 0.24],
        xyaxes=[0.0, -1.0, 0.0, 0.2, 0.0, 0.98],
        fovy=68.0,
    )

    chassis.add_site(name="chassis_imu", pos=[0.0, 0.0, 0.09], size=[0.015, 0.015, 0.015], rgba=[0.0, 1.0, 1.0, 0.0])
    chassis.add_site(
        name="front_lidar_site",
        pos=[0.24, 0.0, 0.12],
        quat=[math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
        size=[0.012, 0.012, 0.012],
        rgba=[1.0, 0.2, 0.2, 0.0],
    )
    spec.add_sensor(name="imu_accel", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="chassis_imu")
    spec.add_sensor(name="imu_gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="chassis_imu")
    spec.add_sensor(name="wheel_l_vel", type=mujoco.mjtSensor.mjSENS_JOINTVEL, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname="left_wheel_joint")
    spec.add_sensor(name="wheel_r_vel", type=mujoco.mjtSensor.mjSENS_JOINTVEL, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname="right_wheel_joint")
    spec.add_sensor(
        name="front_rangefinder",
        type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="front_lidar_site",
        intprm=[1, 0, 0],
    )

    for mech in world.mechanisms:
        if mech.mechanism_type == "valve":
            spec.add_sensor(name=f"pos_{mech.entity_id}", type=mujoco.mjtSensor.mjSENS_JOINTPOS, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=f"jnt_{mech.entity_id}")
    for door in world.doorways:
        if door.motorized and door.door_id:
            spec.add_sensor(name=f"pos_{door.door_id}", type=mujoco.mjtSensor.mjSENS_JOINTPOS, objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=f"jnt_{door.door_id}")

    return spec


def compile_world(
    world: FacilityWorld,
    config: EnvConfig | None = None,
    *,
    debug_markers: bool | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = build_mujoco_spec(world, config, debug_markers=debug_markers)
    model = spec.compile()
    data = mujoco.MjData(model)
    for mech in world.mechanisms:
        if mech.mechanism_type == "valve":
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"jnt_{mech.entity_id}")
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{mech.entity_id}")
            val = float(mech.initial_setting) * 6.283
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = val
            if aid >= 0:
                data.ctrl[aid] = val
    mujoco.mj_forward(model, data)
    return model, data
