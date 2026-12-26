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


def yaw_to_quat(yaw: float) -> list[float]:
    return [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]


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
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.68]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.38]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]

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
        rgb2=[0.20, 0.23, 0.27],
        markrgb=[0.35, 0.40, 0.46],
        width=256,
        height=256,
    )
    floor_mat = spec.add_material(
        name="floor_mat", texuniform=True, texrepeat=[1.0, 1.0], reflectance=0.08
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"

    spec.add_material(name="wall_mat", rgba=[0.50, 0.54, 0.60, 1.0], roughness=0.7)
    spec.add_material(name="rack_mat", rgba=[0.26, 0.30, 0.36, 1.0], roughness=0.6)
    spec.add_material(name="debris_mat", rgba=[0.88, 0.48, 0.12, 1.0], roughness=0.5)
    spec.add_material(name="chassis_mat", rgba=[0.14, 0.36, 0.68, 1.0], roughness=0.35)
    spec.add_material(name="bumper_mat", rgba=[0.95, 0.76, 0.12, 1.0], roughness=0.4)
    spec.add_material(name="wheel_mat", rgba=[0.12, 0.13, 0.15, 1.0], roughness=0.8)
    spec.add_material(name="sensor_mat", rgba=[0.10, 0.85, 0.95, 1.0], emission=0.4)
    spec.add_material(name="puddle_mat", rgba=[0.14, 0.55, 0.88, 0.65], reflectance=0.45)
    spec.add_material(name="valve_mat", rgba=[0.85, 0.15, 0.15, 1.0], roughness=0.3)
    spec.add_material(name="door_mat", rgba=[0.22, 0.44, 0.58, 0.92], roughness=0.4)

    min_x, max_x, min_y, max_y = world.bounds
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y)

    spec.worldbody.add_light(
        name="sun_main",
        pos=[cx, cy, max(7.0, span * 0.9)],
        dir=[0.15, 0.2, -1.0],
        diffuse=[0.75, 0.75, 0.75],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[cx - span * 0.5, cy - span * 0.5, 5.5],
        dir=[0.3, 0.3, -1.0],
        diffuse=[0.30, 0.32, 0.36],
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

    # Bay pads & AGV corridor caution lanes
    for room in world.rooms:
        if room.room_id == "R0":
            rgba = [0.16, 0.48, 0.30, 0.48]
        elif room.is_agv_lane:
            rgba = [0.78, 0.62, 0.12, 0.22]
        elif room.is_dark:
            rgba = [0.06, 0.07, 0.10, 0.60]
        else:
            rgba = [0.28, 0.34, 0.42, 0.22]
        spec.worldbody.add_geom(
            name=f"pad_{room.room_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[room.center_x, room.center_y, 0.002],
            size=[1.95 if room.is_agv_lane else 0.48, 0.55 if room.is_agv_lane else 0.48, 0.002],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )

    # Charging dock station in R0
    for dock in world.docks:
        spec.worldbody.add_geom(
            name=f"dock_pad_{dock.dock_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[dock.x, dock.y, 0.012],
            size=[0.36, 0.36, 0.012],
            rgba=[0.12, 0.78, 0.42, 0.9],
            contype=0,
            conaffinity=0,
        )
        spec.worldbody.add_geom(
            name=f"dock_post_{dock.dock_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[dock.x - 0.32, dock.y, 0.30],
            size=[0.07, 0.24, 0.30],
            rgba=[0.18, 0.24, 0.28, 1.0],
        )

    # Walls
    for w in world.walls:
        spec.worldbody.add_geom(
            name=w.name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[w.x, w.y, w.height * 0.5],
            size=[w.half_x, w.half_y, w.height * 0.5],
            material="wall_mat",
            solref=[0.005, 1.0],
        )

    # Motorized overhead roll-up access-control doors (real MuJoCo vertical slide joints + actuators!)
    for door in world.doorways:
        if not (door.motorized and door.door_id):
            continue
        hx = door.width * 0.43 if door.orientation == "horizontal" else 0.055
        hy = 0.055 if door.orientation == "horizontal" else door.width * 0.43
        lift_max = cfg.wall_height + 0.15
        dbody = spec.worldbody.add_body(
            name=f"body_{door.door_id}",
            pos=[door.x, door.y, cfg.wall_height * 0.48],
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

    # Heavy immovable pallet racks (> 11 kg limit)
    for obs in world.static_obstacles:
        spec.worldbody.add_geom(
            name=f"static_{obs.obstacle_id}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[obs.x, obs.y, obs.height * 0.5],
            size=[obs.half_x, obs.half_y, obs.height * 0.5],
            material="rack_mat",
            solref=[0.005, 1.0],
        )

    # Actuated facility mechanisms (real MuJoCo hinge joint on manifold valve + light/fan panels)
    for mech in world.mechanisms:
        if mech.mechanism_type == "valve":
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_pipe",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[mech.x, mech.y, 0.22],
                size=[0.06, 0.22, 0.0],
                rgba=[0.42, 0.46, 0.52, 1.0],
                contype=0,
                conaffinity=0,
            )
            vbody = spec.worldbody.add_body(
                name=f"body_{mech.entity_id}", pos=[mech.x, mech.y, 0.46]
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
            # White crossbar spoke so valve rotation is visibly clear in MuJoCo!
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
                name=f"mech_{mech.entity_id}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[mech.x, mech.y, 0.45],
                size=[0.18, 0.08, 0.0],
                rgba=[0.22, 0.65, 0.78, 1.0],
                contype=0,
                conaffinity=0,
            )
        elif mech.mechanism_type == "breaker":
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, 0.45],
                size=[0.11, 0.16, 0.22],
                rgba=[0.88, 0.20, 0.14, 1.0],
                contype=0,
                conaffinity=0,
            )
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}_handle",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, 0.52],
                size=[0.13, 0.04, 0.04],
                rgba=[0.98, 0.88, 0.12, 1.0],
                contype=0,
                conaffinity=0,
            )
        else:
            spec.worldbody.add_geom(
                name=f"mech_{mech.entity_id}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mech.x, mech.y, 0.45],
                size=[0.08, 0.14, 0.16],
                rgba=[0.85, 0.85, 0.25, 1.0],
                contype=0,
                conaffinity=0,
            )

    # Floor condensation puddles
    for hz in world.hazards:
        if hz.has_puddle:
            spec.worldbody.add_geom(
                name=f"puddle_{hz.hazard_id}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[hz.x, hz.y, 0.005],
                size=[0.46, 0.004, 0.0],
                material="puddle_mat",
                contype=0,
                conaffinity=0,
            )

    # Light clearable crates (< 11 kg)
    for deb in world.debris:
        dbody = spec.worldbody.add_body(
            name=f"debris_{deb.debris_id}",
            pos=[deb.x, deb.y, deb.height * 0.5 + 0.002],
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

    # Dynamic Mocap Entity 1: Autonomous Pallet AGV (agv_01)
    ax0, ay0 = world.dynamic_cfg.agv_waypoints[0]
    agv_body = spec.worldbody.add_body(name="agv_01", pos=[ax0, ay0, 0.16], mocap=True)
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

    # Dynamic Mocap Entity 2: Floor Technician NPC (tech_1)
    tx0, ty0 = world.dynamic_cfg.tech_waypoints[0]
    tech_body = spec.worldbody.add_body(name="tech_1", pos=[tx0, ty0, 0.0], mocap=True)
    tech_body.add_geom(
        name="geom_tech_1",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.45],
        size=[0.18, 0.44, 0.0],
        rgba=[0.16, 0.24, 0.42, 1.0],
    )
    tech_body.add_geom(
        name="tech_1_vest",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.85],
        size=[0.15, 0.20, 0.22],
        rgba=[0.74, 0.96, 0.14, 1.0],
        contype=0,
        conaffinity=0,
    )
    tech_body.add_geom(
        name="tech_1_head",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 1.20],
        size=[0.12, 0.0, 0.0],
        rgba=[0.90, 0.74, 0.62, 1.0],
        contype=0,
        conaffinity=0,
    )
    tech_body.add_geom(
        name="tech_1_hardhat",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 1.31],
        size=[0.135, 0.045, 0.0],
        rgba=[0.98, 0.82, 0.08, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Debug hazard markers
    if show_markers:
        for hz in world.hazards:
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
                pos=[hz.x, hz.y, 0.28],
                size=[0.22, 0.0, 0.0],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )

    # Differential-drive inspection robot with front arm/payload mast
    chassis = spec.worldbody.add_body(
        name="robot_chassis",
        pos=[world.spawn_x, world.spawn_y, CHASSIS_Z],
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

    # Native MuJoCo hardware sensors (populates the live viewer 'Sensor data' plot!)
    chassis.add_site(name="chassis_imu", pos=[0.0, 0.0, 0.09], size=[0.015, 0.015, 0.015], rgba=[0.0, 1.0, 1.0, 0.0])
    # Forward-facing raycast site (+Z axis of site points along chassis +X via 90° Y rotation)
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
    # Initialize valve joint positions to their initial_setting (e.g., 1.0 = open = 2*pi rad)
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
