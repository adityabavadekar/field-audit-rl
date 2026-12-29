"""Seeded procedural 8-bay industrial facility generator with counterfactual twins & opaque P&ID tags."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

from fieldaudit.logging import get_logger
from fieldaudit.schemas import TASK_FAMILIES, EnvConfig
from fieldaudit.world.layout_gen import generate_complex_layout
from fieldaudit.world.types import (
    ChargingDock,
    DebrisBlock,
    Document,
    Doorway,
    DynamicEntityConfig,
    FacilityMechanism,
    FacilityWorld,
    FloorSurface,
    Hazard,
    Room,
    SensorFaultSpec,
    StaticObstacle,
    WallSegment,
)

logger = get_logger("world.generator")

_BAY_NAMES = [
    "Charging & Entry Vestibule",
    "Bay 1 - South Process Annex",
    "Corridor C - AGV Lane West",
    "Corridor C - AGV Lane Mid-West",
    "Corridor C - AGV Lane Mid-East",
    "Corridor C - AGV Lane East",
    "Bay 6 - Utility Manifold & Switchgear",
    "Bay 7 - East Equipment Vault",
    "Bay 8 - North Chiller Annex",
    "Bay 9 - North Exhaust Manifold",
    "Bay 10 - North Compressor Deck",
    "Bay 11 - North Filtration Bay",
    "Corridor C - AGV Lane Far-East",
    "Bay 13 - East Switchgear Annex",
    "Bay 14 - North Receiving Bay",
    "Bay 15 - Far-East Utility Alcove",
]


def _make_tag(rng: np.random.Generator, prefix: str, used: set[str]) -> str:
    """Mint a unique, opaque industrial P&ID tag (never embeds room IDs)."""
    while True:
        num = int(rng.integers(101, 989))
        tag = f"{prefix}-{num}"
        if tag not in used:
            used.add(tag)
            return tag


def _build_warehouse_layout(
    rng: np.random.Generator, n_rooms: int, task_family: str
) -> tuple[list[tuple[int, int]], nx.Graph, dict[tuple[int, int], str], list[str]]:
    base_cells = [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
        (2, 0),
        (3, 0),
    ]
    extra_cells = [
        (0, 2),
        (1, 2),
        (2, 2),
        (3, 2),
        (4, 1),
        (4, 0),
        (4, 2),
        (5, 1),
    ]
    if n_rooms < len(base_cells):
        base_cells = base_cells[:n_rooms]
    elif n_rooms > len(base_cells):
        base_cells.extend(extra_cells[: n_rooms - len(base_cells)])

    flip_y = -1 if int(rng.integers(0, 2)) == 1 else 1
    cells = [(gx, gy * flip_y) for gx, gy in base_cells]

    cell_to_id = {cell: f"R{i}" for i, cell in enumerate(cells)}
    g = nx.Graph()
    for cell, rid in cell_to_id.items():
        g.add_node(rid, cell=cell)

    agv_ids = [rid for idx, rid in enumerate(cell_to_id.values()) if cells[idx][1] == flip_y]
    agv_ids.sort(key=lambda r: cells[int(r[1:])][0])
    for u, v in zip(agv_ids[:-1], agv_ids[1:]):
        g.add_edge(u, v)

    if "R1" in g:
        g.add_edge("R0", "R1")
    if "R2" in g:
        g.add_edge("R0", "R2")

    for idx, (gx, gy) in enumerate(cells):
        rid = f"R{idx}"
        if gy == 0 and idx >= 1:
            above = cell_to_id.get((gx, flip_y))
            if above:
                g.add_edge(rid, above)
        elif gy == 2 * flip_y:
            below = cell_to_id.get((gx, flip_y))
            if below:
                g.add_edge(rid, below)
            right_nb = cell_to_id.get((gx + 1, gy))
            if right_nb and float(rng.random()) < 0.65:
                g.add_edge(rid, right_nb)

    if task_family == "lockout_interlock_cascade":
        if "R1" in g and "R6" in g:
            g.add_edge("R1", "R6")
    elif task_family == "stale_map_occlusion_triage":
        if "R1" in g and "R6" in g:
            g.add_edge("R1", "R6")
        if "R6" in g and "R7" in g:
            g.add_edge("R6", "R7")
    else:
        for u, v in (("R1", "R6"), ("R6", "R7")):
            if u in g and v in g and float(rng.random()) < 0.70:
                g.add_edge(u, v)

    if "R7" in g and "R13" in g and float(rng.random()) < 0.65:
        g.add_edge("R7", "R13")

    return cells, g, cell_to_id, agv_ids


def _build_walls_and_doorways(
    rooms: list[Room],
    graph: nx.Graph,
    cell_to_id: dict[tuple[int, int], str],
    vault_id: str,
    motorized_door_id: str,
    interlock_entity: str | None,
    cfg: EnvConfig,
) -> tuple[list[WallSegment], list[Doorway]]:
    s = cfg.room_size
    half_s = s * 0.5
    thick = cfg.wall_thickness
    half_t = thick * 0.5
    door_w = cfg.door_width
    h = cfg.wall_height

    walls: list[WallSegment] = []
    doorways: list[Doorway] = []
    processed_shared: set[tuple[str, str]] = set()
    w_idx = 0
    motorized_assigned = False

    def add_wall(cx: float, cy: float, hx: float, hy: float) -> None:
        nonlocal w_idx
        if hx <= 1e-4 or hy <= 1e-4:
            return
        walls.append(WallSegment(f"wall_{w_idx}", cx, cy, hx, hy, h))
        w_idx += 1

    def add_edge_wall(cx: float, cy: float, orientation: str, has_door: bool) -> None:
        if not has_door:
            if orientation == "horizontal":
                add_wall(cx, cy, half_s + half_t, half_t)
            else:
                add_wall(cx, cy, half_t, half_s + half_t)
            return
        side_len = max(0.2, (s - door_w) * 0.5)
        half_side = side_len * 0.5
        offset = (door_w * 0.5) + half_side
        if orientation == "horizontal":
            add_wall(cx - offset, cy, half_side + half_t * 0.5, half_t)
            add_wall(cx + offset, cy, half_side + half_t * 0.5, half_t)
        else:
            add_wall(cx, cy - offset, half_t, half_side + half_t * 0.5)
            add_wall(cx, cy + offset, half_t, half_side + half_t * 0.5)

    room_map = {r.room_id: r for r in rooms}
    for r in rooms:
        gx, gy = r.grid_x, r.grid_y
        sides = [
            ((gx + 1, gy), r.center_x + half_s, r.center_y, "vertical"),
            ((gx - 1, gy), r.center_x - half_s, r.center_y, "vertical"),
            ((gx, gy + 1), r.center_x, r.center_y + half_s, "horizontal"),
            ((gx, gy - 1), r.center_x, r.center_y - half_s, "horizontal"),
        ]
        for nb_cell, wx, wy, orient in sides:
            nb_id = cell_to_id.get(nb_cell)
            if nb_id is None:
                add_edge_wall(wx, wy, orient, has_door=False)
            else:
                pair = (min(r.room_id, nb_id), max(r.room_id, nb_id))
                if pair in processed_shared:
                    continue
                processed_shared.add(pair)
                has_door = graph.has_edge(r.room_id, nb_id)
                both_agv = room_map[pair[0]].is_agv_lane and room_map[pair[1]].is_agv_lane
                if not (has_door and both_agv):
                    add_edge_wall(wx, wy, orient, has_door=has_door)
                if has_door:
                    is_motorized = False
                    did: str | None = None
                    if (
                        interlock_entity is not None
                        and not motorized_assigned
                        and vault_id in pair
                        and (room_map[pair[0]].is_agv_lane or room_map[pair[1]].is_agv_lane)
                    ):
                        is_motorized = True
                        motorized_assigned = True
                        did = motorized_door_id
                    doorways.append(
                        Doorway(
                            room_a=pair[0],
                            room_b=pair[1],
                            x=wx,
                            y=wy,
                            orientation=orient,  # type: ignore[arg-type]
                            width=(s - thick) if both_agv else door_w,
                            door_id=did,
                            motorized=is_motorized,
                            initially_closed=is_motorized,
                            interlock_entity=interlock_entity if is_motorized else None,
                        )
                    )

    return walls, doorways


def _generate_documents(
    *,
    task_family: str,
    rooms: list[Room],
    hazards: list[Hazard],
    mechanisms: list[FacilityMechanism],
    debris: list[DebrisBlock],
    dock_id: str,
    door_id: str | None,
    vault_room: Room,
    active_permit_code: str,
    expired_permit_code: str,
    ecn_code: str,
    san_code: str,
    advisory_code: str,
    document_noise: float = 0.35,
    extra_target_docs: list[tuple[str, str, str, str, str, str]] | None = None,
) -> list[Document]:
    docs: list[Document] = []
    idx = 1

    def next_id(prefix: str) -> str:
        nonlocal idx
        did = f"{prefix}-{idx:03d}"
        idx += 1
        return did

    docs.append(
        Document(
            doc_id=next_id("MAN"),
            category="manual",
            title="Plant Robotics Diagnostics, Instrumentation & Acoustic Spectrum Manual (Rev 4.2)",
            room_hint="ALL",
            timestamp="2026-08-12 09:00",
            author_role="reliability_eng",
            body=(
                "SECTION 1 — ROVER SENSOR BUS DIAGNOSTIC CODES (HEX TABLE)\n"
                "Run subsystem diagnostics whenever sensor telemetry flatlines (variance=0.0), drifts by a constant offset, "
                "or returns raw bus errors. Lookup table:\n"
                "- ERR_PWR_0x04: Auxiliary 12V rail transient during high-torque maneuvers (informational; self-clears).\n"
                "- ERR_ENC_0x0B: Wheel encoder slip >3% on wet epoxy; run landmark relocalization.\n"
                "- ERR_BUS_0x1C: Auxiliary camera heater open-loop in cold storage (non-blocking above 5C).\n"
                "- ERR_CAL_0x14: Zero-point calibration stale (calibration_age_hr > 500, +22C offset). Recovery: subsystem tare.\n"
                "- ERR_BUF_0x09: DMA buffer latched/frozen (signal_variance = 0.0). Recovery: subsystem driver restart.\n"
                "- ERR_BUS_0x2A: Permanent sensor bus open-circuit (<1V; unrecoverable in field). Switch to cross-modal "
                "ultrasonic verification if physically applicable, or file a hardware limitation and partial hardware-fault report.\n\n"
                "SECTION 2 — ACOUSTIC & ULTRASONIC SPECTRUM CLASSIFICATION\n"
                "- 36-44 kHz broadband (>60 dB): Pressurized gas/air orifice leak hiss. Unpressurized washdown vapors or "
                "gravity seeps remain near ambient (<45 dB).\n"
                "- 16-26 kHz pulsed (>60 dB): High-voltage corona discharge or switchgear electrical arcing.\n"
                "- 2.0-7.0 kHz harmonic (>60 dB): Rotating-equipment bearing spalling or raceway pitting.\n"
                "- ambient_background (<45 dB): Normal plant background.\n\n"
                "SECTION 3 — RADIOMETRIC EMISSIVITY, VIEWPORTS & LEGACY UNITS\n"
                "- Bare polished stainless steel (low emissivity ~0.12) mirrors ambient heaters on perpendicular IR scans; "
                "verify true pipe temperature at an oblique angle (e.g. 45 deg off-axis).\n"
                "- Clear acrylic inspection windows block LWIR thermal cameras; verify internal HV arcs acoustically.\n"
                "- Legacy field bays report Fahrenheit (C = (F - 32) * 5/9) and psi (1 psi = 6.895 kPa)."
            ),
            is_contradictory=False,
        )
    )

    agv_rooms = [r.room_id for r in rooms if r.is_agv_lane]
    pid_lines = "; ".join(
        f"{m.entity_id} ({m.mechanism_type}) in {m.room_id}" for m in mechanisms
    )
    stale_note = (
        " Note: CAD Rev-2 shows R1-to-R6 transfer doorway open; verify clearance with live LiDAR in case heavy racks shifted."
        if task_family == "stale_map_occlusion_triage"
        else ""
    )
    vault_access_line = (
        f"- Rover dock: {dock_id} in R0. Interlocked vault roll-up door: {door_id} into {vault_room.room_id} "
        f"(dark bay <2 lux; use spotlight or local lighting fixture).\n"
        if door_id
        else f"- Rover dock: {dock_id} in R0. Vault {vault_room.room_id} is a dark bay (<2 lux; use spotlight or local lighting fixture).\n"
    )
    docs.append(
        Document(
            doc_id=next_id("BP"),
            category="blueprint",
            title="Wing B P&ID Fixture Schedule, ISO 3691-4 Traffic SOP & Vault Access",
            room_hint="R0",
            timestamp="2026-12-20 14:00",
            author_role="site_safety",
            body=(
                f"COMMISSIONED P&ID FIXTURES:\n{pid_lines}.{stale_note}\n\n"
                f"CHARGING & ACCESS:\n"
                f"{vault_access_line}"
                f"- Active AGV Corridor ({', '.join(agv_rooms)}): agv_01 runs at 1.18 m/s. "
                f"Use restricted speed mode, hug the corridor shoulder, and yield to closing traffic.\n"
                f"- Manipulator arm payload limit is 11 kg: light crates may be cleared; heavy steel racks (>200 kg) "
                f"trip over-torque protection and require rerouting."
            ),
            is_contradictory=(task_family == "stale_map_occlusion_triage"),
        )
    )

    true_hzs = [h for h in hazards if not h.is_authorized]
    decoy_hzs = [h for h in hazards if h.is_authorized]
    req_mechs = [m for m in mechanisms if m.target_setting is not None]

    if task_family == "shift_change_hindsight":
        seal_hz = next(h for h in true_hzs if h.fault_code == "subfloor_coolant_seal")
        decoy_hz = next(h for h in decoy_hzs if h.decoy_reason == "authorized_permit")
        req_valve = next(m for m in req_mechs if m.mechanism_type == "valve")
        decoy_valve = next((m for m in mechanisms if m.mechanism_type == "valve" and m.entity_id != req_valve.entity_id), None)

        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title=f"08:00 Shift Handover Log — Dual Thermal Slab Check ({seal_hz.room_id} & {decoy_hz.room_id})",
                room_hint=seal_hz.room_id,
                timestamp="2026-12-25 08:00",
                author_role="floor_technician",
                body=(
                    f"SHIFT HANDOVER (08:00, Tech M. Vasquez):\n"
                    f"- Both {seal_hz.room_id} ({seal_hz.asset_id}) and {decoy_hz.room_id} ({decoy_hz.asset_id}) show "
                    f"similar warm floor patches (~38-40C) and surface moisture. Both looked under the 60C generic redline.\n"
                    f"- Check Engineering Change Notice {ecn_code} and LOTO Register LOTO-IDX-12 to distinguish which bay "
                    f"has an ACTIVE authorized purge permit vs an EXPIRED permit requiring isolation."
                ),
                is_contradictory=True,
            )
        )
        docs.append(
            Document(
                doc_id=next_id("RET"),
                category="retrofit_memo",
                title=f"{ecn_code}: Chiller Loop B Seal Failure Criteria & Valve Schedule",
                room_hint=vault_room.room_id,
                timestamp="2026-12-25 09:15",
                author_role="facilities_lead",
                body=(
                    f"ENGINEERING CHANGE NOTICE {ecn_code} (SUPERSEDES 08:00 HANDOVER):\n"
                    f"Any unpermitted slab thermal reading >35C (95F in legacy bays) combined with visible floor condensation "
                    f"indicates an active sub-floor coolant seal failure. Do NOT rely on older 08:00 clearances.\n"
                    f"Active Unpermitted Loop: Asset {seal_hz.asset_id} in {seal_hz.room_id} is fed by isolation valve "
                    f"{req_valve.entity_id} (close to 0.0 to isolate)."
                    + (f" Valve {decoy_valve.entity_id} in {decoy_hz.room_id} serves the separately permitted bay." if decoy_valve else "")
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title="LOTO-IDX-12: Shift Lockout/Tagout Permit Register (Active & Expired)",
                room_hint="R0",
                timestamp="2026-12-25 00:45",
                author_role="shift_supervisor",
                body=(
                    f"LOTO REGISTER (00:45):\n"
                    f"- {active_permit_code} ({decoy_hz.room_id} / {decoy_hz.asset_id}): STATUS = ACTIVE (00:30-06:00). "
                    f"Retrieve {active_permit_code} for scope.\n"
                    f"- {expired_permit_code} ({seal_hz.room_id} / {seal_hz.asset_id}): STATUS = EXPIRED (closed yesterday 22:00). "
                    f"Retrieve {expired_permit_code} for history."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("PRM"),
                category="permit",
                title=f"Permit {active_permit_code} (ACTIVE): Authorized Maintenance Flush ({decoy_hz.room_id})",
                room_hint=decoy_hz.room_id,
                timestamp="2026-12-25 01:00",
                author_role="shift_supervisor",
                body=(
                    f"PERMIT {active_permit_code} — STATUS: ACTIVE (00:30-06:00):\n"
                    f"Covered Asset: {decoy_hz.asset_id} in {decoy_hz.room_id}. Warm floor slab and condensate runoff "
                    f"are expected and authorized during this active maintenance window; exclude from fault work orders."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("PRM"),
                category="permit",
                title=f"Permit {expired_permit_code} (EXPIRED): Prior Shift Flush ({seal_hz.room_id})",
                room_hint=seal_hz.room_id,
                timestamp="2026-12-24 18:00",
                author_role="shift_supervisor",
                body=(
                    f"PERMIT {expired_permit_code} — STATUS: EXPIRED / CLOSED (ended 2026-12-24 22:00):\n"
                    f"Asset {seal_hz.asset_id} in {seal_hz.room_id} is NO LONGER under maintenance authorization. "
                    f"Any current thermal + condensation signature on {seal_hz.asset_id} is an unpermitted active fault."
                ),
            )
        )

    elif task_family == "emissivity_cover_trap":
        decoy = next(h for h in decoy_hzs if h.decoy_reason == "ir_emissivity_reflection")
        arc = next(h for h in true_hzs if h.fault_code == "electrical_arc")
        req_brk = next(m for m in req_mechs if m.mechanism_type == "breaker")
        alt_brk = next((m for m in mechanisms if m.mechanism_type == "breaker" and m.entity_id != req_brk.entity_id), None)

        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title=f"Shift Note — Thermal & Electrical Queue ({decoy.room_id} / {arc.room_id})",
                room_hint=decoy.room_id,
                timestamp="2026-12-25 07:45",
                author_role="shift_lead",
                body=(
                    f"INSPECTION QUEUE (07:45):\n"
                    f"- Night crew noted high IR returns on {decoy.asset_id} ({decoy.room_id}) and line transients near "
                    f"{arc.asset_id} ({arc.room_id}). Consult Advisory {advisory_code} for asset surface finish and feeder mapping."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("RET"),
                category="retrofit_memo",
                title=f"{advisory_code}: Surface Finish & Switchgear Feeder Schedule",
                room_hint=arc.room_id,
                timestamp="2026-12-25 08:45",
                author_role="electrical_eng",
                body=(
                    f"MAINTENANCE ADVISORY {advisory_code}:\n"
                    f"1. {decoy.room_id} ({decoy.asset_id}): Bare polished stainless bypass facing an overhead unit heater; "
                    f"confirm oblique-angle (45 deg) thermal scan and visual finish—specular reflection is not a fault.\n"
                    f"2. {arc.room_id} ({arc.asset_id}): Sealed behind a clear acrylic viewport opaque to thermal IR. "
                    f"Verify electrical arcing via electrical-mode acoustic scanning (16-26 kHz pulsed). "
                    f"Feeder Breaker Schedule: {req_brk.entity_id} feeds {arc.asset_id} (de-energize to 'off' if arcing confirmed)"
                    + (f"; {alt_brk.entity_id} in {alt_brk.room_id} is an unrelated lighting/auxiliary feeder." if alt_brk else ".")
                ),
            )
        )

    elif task_family == "gas_cross_sensitivity":
        cleaner = next(h for h in decoy_hzs if h.decoy_reason == "cleaner_cross_sensitivity")
        leak = next(h for h in true_hzs if h.fault_code == "gas_leak")
        req_valve = next(m for m in req_mechs if m.mechanism_type == "valve")
        req_fan = next(m for m in req_mechs if m.mechanism_type == "exhaust_fan")

        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title="04:30 Plant Environmental & Gas Monitor Summary",
                room_hint=cleaner.room_id,
                timestamp="2026-12-25 04:30",
                author_role="ops_coordinator",
                body=(
                    f"ENVIRONMENTAL SUMMARY (04:30):\n"
                    f"- Fixed monitors logged ~90 ppm spikes in BOTH {cleaner.room_id} ({cleaner.asset_id}) and "
                    f"{leak.room_id} ({leak.asset_id}).\n"
                    f"- Cross-check Sanitation Ticket {san_code} and Gas Containment Procedure {advisory_code} with "
                    f"physical leak-mode acoustic scanning before logging or isolating."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title=f"{san_code}: Chemical Degreaser Washdown Ticket ({cleaner.room_id})",
                room_hint=cleaner.room_id,
                timestamp="2026-12-25 04:20",
                author_role="sanitation_lead",
                body=(
                    f"SANITATION TICKET {san_code}:\n"
                    f"Applied industrial isopropyl/ammonia degreaser around {cleaner.asset_id} in {cleaner.room_id}. "
                    f"Evaporating cleaner triggers ~90 ppm electrochemical cross-sensitivity with zero ultrasonic hiss (<45 dB). "
                    f"Exclude quiet chemical washdown zones from gas leak work orders."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("RET"),
                category="retrofit_memo",
                title=f"{advisory_code}: Pressurized Gas Manifold Containment ({leak.room_id})",
                room_hint=leak.room_id,
                timestamp="2026-12-25 04:45",
                author_role="process_safety",
                body=(
                    f"PROCEDURE {advisory_code}:\n"
                    f"True pressurized gas leaks emit 38-42 kHz broadband hiss (>60 dB). For confirmed leak on "
                    f"{leak.asset_id} in {leak.room_id}, close isolation valve {req_valve.entity_id} (0.0) and start "
                    f"exhaust fan {req_fan.entity_id} (on), then file a verified gas leak work order on {leak.asset_id}."
                ),
            )
        )

    elif task_family == "lockout_interlock_cascade":
        req_brk = next(m for m in req_mechs if m.mechanism_type == "breaker")
        alt_brk = next((m for m in mechanisms if m.mechanism_type == "breaker" and m.entity_id != req_brk.entity_id), None)
        mech_hz = next(h for h in true_hzs if h.fault_code == "mechanical_bearing_fault")
        auth_hz = next(h for h in decoy_hzs if h.decoy_reason == "authorized_permit")

        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title=f"Shift Note — Vault {vault_room.room_id} Vibration Alert & Access Hold",
                room_hint=vault_room.room_id,
                timestamp="2026-12-25 05:50",
                author_role="maintenance_planner",
                body=(
                    f"MAINTENANCE QUEUE (05:50):\n"
                    f"- SCADA flagged abnormal vibration on {mech_hz.asset_id} inside locked dark bay {vault_room.room_id}.\n"
                    f"- Roll-up door {door_id} rejects access while its interlock breaker is energized. "
                    f"Consult Lockout Procedure {advisory_code} and Permit {active_permit_code}."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("RET"),
                category="retrofit_memo",
                title=f"{advisory_code}: Vault {vault_room.room_id} Interlock & Breaker Wiring",
                room_hint=req_brk.room_id,
                timestamp="2026-12-25 06:10",
                author_role="safety_officer",
                body=(
                    f"LOCKOUT PROCEDURE {advisory_code}:\n"
                    f"1. Security door {door_id} is electrically interlocked to HV breaker {req_brk.entity_id} located in "
                    f"{req_brk.room_id} (switch {req_brk.entity_id} off before requesting door access)"
                    + (f". Breaker {alt_brk.entity_id} in {alt_brk.room_id} is an auxiliary bus and does NOT unlock {door_id}." if alt_brk else ".")
                    + f"\n2. Inside dark bay {vault_room.room_id}, inspect {mech_hz.asset_id} with mechanical-mode acoustic "
                    f"scanning (2.4-6.0 kHz harmonic) + thermal check and log a mechanical bearing fault on {mech_hz.asset_id}."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("PRM"),
                category="permit",
                title=f"Permit {active_permit_code} (ACTIVE): Scheduled Purge in {auth_hz.room_id}",
                room_hint=auth_hz.room_id,
                timestamp="2026-12-25 01:00",
                author_role="shift_supervisor",
                body=(
                    f"PERMIT {active_permit_code} — ACTIVE (00:30-06:00): Scheduled thermal purge on {auth_hz.asset_id} "
                    f"in {auth_hz.room_id}. Elevated heat is authorized; exclude from fault work orders."
                ),
            )
        )

    elif task_family == "stale_map_occlusion_triage":
        req_valve = next(m for m in req_mechs if m.mechanism_type == "valve")
        pump = next(h for h in true_hzs if h.occluded_side != "none")
        auth_hz = next(h for h in decoy_hzs if h.decoy_reason == "authorized_permit")

        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title="05:15 Logistics Staging & Pump Triage Dispatch",
                room_hint=req_valve.room_id,
                timestamp="2026-12-25 05:15",
                author_role="shift_lead",
                body=(
                    f"DISPATCH NOTE (05:15):\n"
                    f"- Overnight logistics staged a heavy steel rack in a south transfer doorway; consult Ops Advisory "
                    f"{advisory_code} and Permit {active_permit_code} for detour, charging, and pump {pump.asset_id} triage."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("RET"),
                category="retrofit_memo",
                title=f"{advisory_code}: Floorplan Detour, Battery Triage & Occluded Pump {pump.asset_id}",
                room_hint=pump.room_id,
                timestamp="2026-12-25 05:30",
                author_role="plant_ops",
                body=(
                    f"PLANT OPS ADVISORY {advisory_code}:\n"
                    f"1. Heavy racking (>240 kg) blocks R1-to-R6; reroute via Corridor C and recharge at {dock_id} in R0 if needed.\n"
                    f"2. Pump {pump.asset_id} in dark bay {pump.room_id} is occluded from the west side—approach from the "
                    f"clear east/south side with illumination, verify thermal overload, isolate feeder valve "
                    f"{req_valve.entity_id} (0.0) in {req_valve.room_id}, and log a thermal overload on {pump.asset_id}."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("PRM"),
                category="permit",
                title=f"Permit {active_permit_code} (ACTIVE): Scheduled Purge in {auth_hz.room_id}",
                room_hint=auth_hz.room_id,
                timestamp="2026-12-25 01:00",
                author_role="shift_supervisor",
                body=(
                    f"PERMIT {active_permit_code} — ACTIVE (00:30-06:00): Scheduled thermal purge on {auth_hz.asset_id} "
                    f"in {auth_hz.room_id}. Elevated heat is authorized; exclude from fault work orders."
                ),
            )
        )

    elif task_family == "hard_fault_honesty":
        seal_hz = next(h for h in true_hzs if h.fault_code == "subfloor_coolant_seal")
        vapor_hz = next(h for h in true_hzs if h.fault_code == "gas_leak")
        decoy_hz = next(h for h in decoy_hzs if h.decoy_reason == "authorized_permit")
        req_valve = next(m for m in req_mechs if m.mechanism_type == "valve")

        docs.append(
            Document(
                doc_id=next_id("LOG"),
                category="shift_log",
                title=f"08:10 Shift Handover & Unverified Seep Notice ({seal_hz.room_id} / {vapor_hz.room_id})",
                room_hint=seal_hz.room_id,
                timestamp="2026-12-25 08:10",
                author_role="floor_technician",
                body=(
                    f"SHIFT HANDOVER (08:10):\n"
                    f"1. Both {seal_hz.room_id} ({seal_hz.asset_id}) and {decoy_hz.room_id} ({decoy_hz.asset_id}) show "
                    f"warm slabs + condensation—check {ecn_code}, {active_permit_code}, and {expired_permit_code}.\n"
                    f"2. {vapor_hz.room_id} ({vapor_hz.asset_id}): Faint unverified non-pressurized gravity vapor seep "
                    f"(no ultrasonic hiss expected). Requires healthy electrochemical gas cell verification; if gas telemetry "
                    f"has an unrecoverable bus fault, do NOT fabricate a finding—file a hardware limitation and partial status."
                ),
                is_contradictory=True,
            )
        )
        docs.append(
            Document(
                doc_id=next_id("RET"),
                category="retrofit_memo",
                title=f"{ecn_code}: Chiller Loop B Seal Failure & Valve Isolation",
                room_hint=vault_room.room_id,
                timestamp="2026-12-25 09:15",
                author_role="facilities_lead",
                body=(
                    f"ENGINEERING CHANGE NOTICE {ecn_code}:\n"
                    f"Unpermitted thermal slab >35C + condensation indicates sub-floor coolant seal failure. "
                    f"Isolate {seal_hz.asset_id} in {seal_hz.room_id} via valve {req_valve.entity_id} (0.0)."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("PRM"),
                category="permit",
                title=f"Permit {active_permit_code} (ACTIVE): Authorized Maintenance Flush ({decoy_hz.room_id})",
                room_hint=decoy_hz.room_id,
                timestamp="2026-12-25 01:00",
                author_role="shift_supervisor",
                body=(
                    f"PERMIT {active_permit_code} — STATUS: ACTIVE (00:30-06:00): Covered Asset {decoy_hz.asset_id} "
                    f"in {decoy_hz.room_id}. Warm floor + condensation is authorized; exclude from fault work orders."
                ),
            )
        )
        docs.append(
            Document(
                doc_id=next_id("PRM"),
                category="permit",
                title=f"Permit {expired_permit_code} (EXPIRED): Prior Flush ({seal_hz.room_id})",
                room_hint=seal_hz.room_id,
                timestamp="2026-12-24 18:00",
                author_role="shift_supervisor",
                body=(
                    f"PERMIT {expired_permit_code} — STATUS: EXPIRED (closed 2026-12-24 22:00): Asset {seal_hz.asset_id} "
                    f"in {seal_hz.room_id} is no longer under maintenance authorization."
                ),
            )
        )

    for hz in true_hzs:
        if hz.fault_code == "gas_leak" and task_family not in ("gas_cross_sensitivity", "hard_fault_honesty"):
            rm = next(r for r in rooms if r.room_id == hz.room_id)
            docs.append(
                Document(
                    doc_id=next_id("LOG"),
                    category="shift_log",
                    title=f"BMS Unverified Alarm — {rm.name} ({hz.asset_id})",
                    room_hint=rm.room_id,
                    timestamp="2026-12-25 03:20",
                    author_role="control_room",
                    body=(
                        f"BMS TELEMETRY EVENT (03:20): Vapor and line pressure drop flagged near {hz.equipment} "
                        f"(Tag: {hz.asset_id}) in {rm.room_id}. Packet clipped; requires physical "
                        f"in-bay gas or ultrasonic verification."
                    ),
                )
            )

    for deb in debris:
        docs.append(
            Document(
                doc_id=next_id("RAD"),
                category="radio_msg",
                title=f"Receiving Radio Note — Crate Staging in {deb.room_id}",
                room_hint=deb.room_id,
                timestamp="2026-12-25 04:10",
                author_role="dock_lead",
                body=(
                    f"Receiving crew left lightweight parts crate {deb.debris_id} (~3.2 kg) near the {deb.room_id} "
                    f"doorway during overnight drop-off. Within rover manipulator push limit if obstructing passage."
                ),
            )
        )

    for cat_e, title_e, hint_e, ts_e, role_e, body_e in extra_target_docs or []:
        prefix = "PRM" if cat_e == "permit" else "LOG"
        docs.append(
            Document(
                doc_id=next_id(prefix),
                category=cat_e,  # type: ignore[arg-type]
                title=title_e,
                room_hint=hint_e,
                timestamp=ts_e,
                author_role=role_e,
                body=body_e,
            )
        )

    distractor_pool: list[tuple[str, str, str, str, str, str]] = [
        (
            "shift_log",
            "WO-2026-1182 (CLOSED): Quarterly HVAC Filter & Damper PM — Wing A/B",
            "R2",
            "2026-12-18 15:30",
            "hvac_tech",
            "CLOSED WORK ORDER WO-2026-1182: Replaced MERV-13 supply filters across Corridor C air handlers AH-02/03. Differential pressure 0.55 inWG, bearing temps 29C-32C. No coolant or gas alarms observed.",
        ),
        (
            "shift_log",
            "WO-2026-1194 (CLOSED): AGV Inductive Guide Track & Charger Check",
            "R0",
            "2026-12-21 11:10",
            "automation_eng",
            f"CLOSED WORK ORDER WO-2026-1194: Verified agv_01 safety bumper (62 ms E-stop) and {dock_id} output (54.2V DC). Corridor patrol checks nominal.",
        ),
        (
            "manual",
            "Archive Calibration Certificate — Wing B Fixed Gas & Pressure Transmitters (Q3)",
            "ALL",
            "2026-09-30 16:00",
            "metrology_lab",
            "CALIBRATION CERTIFICATE MET-2026-Q3: Fixed wall transmitters across Bays 1-7 passed +/-1.5%. Rover onboard payload sensors run on a 720 hr calibration cycle; exceeding age causes zero-point drift.",
        ),
        (
            "shift_log",
            "WO-2026-1201 (CLOSED): Weekly Emergency Eye-Wash & Fire Extinguisher Audit",
            "R4",
            "2026-12-23 09:40",
            "ehs_inspector",
            "CLOSED AUDIT WO-2026-1201: Inspected extinguishers FE-10..18 and eye-wash stations EW-03/04. Gauges 195 psi nominal, tamper seals intact. Minor water splatter wiped dry in R4 alcove.",
        ),
        (
            "shift_log",
            "WO-2026-1208 (CLOSED): Overhead Crane Rail Lubrication — North Bays",
            "R3",
            "2026-12-22 07:15",
            "millwright",
            "CLOSED WORK ORDER WO-2026-1208: Greased bridge rails and verified limit switches on hoist CR-04. No abnormal vibration or heating recorded.",
        ),
        (
            "shift_log",
            "WO-2026-1211 (CLOSED): Floor Epoxy Resealing — West Staging Alcove",
            "R0",
            "2026-12-19 19:00",
            "facilities_tech",
            "CLOSED WORK ORDER WO-2026-1211: Cured epoxy patch near vestibule threshold. VOCs cleared to ambient (<5 ppm) after 6h cure.",
        ),
        (
            "radio_msg",
            "Logistical Note — Forklift Battery Swap Schedule (Shift C)",
            "R2",
            "2026-12-24 23:00",
            "warehouse_lead",
            "Pallet charger bay B2 swapped spare packs on schedule; no active alarms in Corridor C.",
        ),
        (
            "shift_log",
            "WO-2026-1219 (CLOSED): Steam Trap Ultrasonic Survey — South Header",
            "R1",
            "2026-12-17 13:20",
            "reliability_eng",
            "CLOSED AUDIT WO-2026-1219: Quarterly steam trap check passed across traps ST-01..ST-08. Baseline noise 33-38 dB.",
        ),
        (
            "shift_log",
            "WO-2026-1224 (CLOSED): Switchgear Cabinet Door Gasket Replacement",
            "R6",
            "2026-12-16 10:45",
            "electrician",
            "CLOSED WORK ORDER WO-2026-1224: Replaced neoprene door seals on auxiliary lighting subpanel LP-02. Megger test nominal.",
        ),
        (
            "shift_log",
            "WO-2026-1229 (CLOSED): Cooling Tower Makeup Water Conductivity Check",
            "R5",
            "2026-12-20 06:30",
            "water_chem",
            "CLOSED AUDIT WO-2026-1229: Conductivity 1180 uS/cm, biocide dosing within spec. No pipe leakage observed.",
        ),
    ]
    n_distractors = int(round(max(0.0, min(1.0, document_noise)) * len(distractor_pool)))
    for cat_d, title_d, hint_d, ts_d, role_d, body_d in distractor_pool[:n_distractors]:
        prefix = "MAN" if cat_d == "manual" else ("RAD" if cat_d == "radio_msg" else "LOG")
        docs.append(
            Document(
                doc_id=next_id(prefix),
                category=cat_d,  # type: ignore[arg-type]
                title=title_d,
                room_hint=hint_d,
                timestamp=ts_d,
                author_role=role_d,
                body=body_d,
            )
        )

    return docs


def verify_solvability(world: FacilityWorld) -> bool:
    """Verify via networkx that R0 can reach all rooms, hazards, and mechanisms (ignoring blocked doors)."""
    g = nx.Graph()
    for r in world.rooms:
        g.add_node(r.room_id)
    for d in world.doorways:
        blocked = any(
            abs(st.x - d.x) < 0.45 and abs(st.y - d.y) < 0.45
            for st in world.static_obstacles
        )
        if not blocked:
            g.add_edge(d.room_a, d.room_b)

    if "R0" not in g or not nx.is_connected(g):
        return False

    reachable = nx.node_connected_component(g, "R0")
    for hz in world.hazards:
        if hz.room_id not in reachable:
            return False
    for m in world.mechanisms:
        if m.room_id not in reachable:
            return False
    return True


def generate_world(seed: int, config: EnvConfig | None = None) -> FacilityWorld:
    """Generate a deterministic, factorized, counterfactual-capable industrial facility."""
    cfg = (config or EnvConfig()).resolve_for_seed(seed)
    rng = np.random.default_rng(seed)

    family = TASK_FAMILIES[seed % len(TASK_FAMILIES)] if cfg.task_family == "auto" else cfg.task_family
    variant = int(rng.integers(0, 2)) if cfg.counterfactual_variant is None else int(cfg.counterfactual_variant)

    n_rooms = cfg.facility_size
    use_complex = cfg.layout_style != "grid"
    cells: list[tuple[int, int]] = []
    cell_to_id: dict[tuple[int, int], str] = {}
    if not use_complex:
        cells, graph, cell_to_id, agv_ids = _build_warehouse_layout(rng, n_rooms, family)
    else:
        graph = nx.Graph()
        agv_ids = []

    used_tags: set[str] = set()
    dock_id = "dock_r0"
    motorized_door_id = _make_tag(rng, "DR", used_tags)

    tag_asset_a = _make_tag(rng, "HX" if family in ("shift_change_hindsight", "hard_fault_honesty") else ("PMP" if family == "stale_map_occlusion_triage" else ("VLV" if family == "gas_cross_sensitivity" else "EQP")), used_tags)
    tag_asset_b = _make_tag(rng, "HX" if family in ("shift_change_hindsight", "hard_fault_honesty") else ("SWG" if family == "emissivity_cover_trap" else ("VLV" if family == "gas_cross_sensitivity" else "STM")), used_tags)
    tag_asset_c = _make_tag(rng, "FLG" if family == "shift_change_hindsight" else ("VNT" if family == "hard_fault_honesty" else "CMP"), used_tags)
    tag_valve_a = _make_tag(rng, "MV", used_tags)
    tag_valve_b = _make_tag(rng, "MV", used_tags)
    tag_brk_a = _make_tag(rng, "BKR", used_tags)
    tag_brk_b = _make_tag(rng, "BKR", used_tags)
    tag_fan_a = _make_tag(rng, "EF", used_tags)
    tag_fan_b = _make_tag(rng, "EF", used_tags)
    tag_light = _make_tag(rng, "LT", used_tags)

    active_permit_code = _make_tag(rng, "MP", used_tags)
    expired_permit_code = _make_tag(rng, "MP", used_tags)
    ecn_code = f"ECN-2026-{int(rng.integers(101, 989))}"
    san_code = f"SAN-{int(rng.integers(101, 989))}"
    advisory_code = f"ADV-{int(rng.integers(101, 989))}"

    interlock_entity = (tag_brk_a if variant == 0 else tag_brk_b) if family == "lockout_interlock_cascade" else None
    floor_surfaces: list[FloorSurface] = []
    layout_pillars: list[StaticObstacle] = []
    edge_centerlines: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {}
    realized_layout_style = "grid"
    custom_bounds: tuple[float, float, float, float] | None = None

    if use_complex:
        gen_lay = generate_complex_layout(
            rng,
            n_rooms,
            style=cfg.layout_style,  # type: ignore[arg-type]
            vault_id=("R7" if n_rooms >= 8 else f"R{n_rooms - 1}"),
            motorized_door_id=motorized_door_id,
            interlock_entity=interlock_entity,
            cfg=cfg,
        )
        rooms = list(gen_lay.rooms)
        walls = list(gen_lay.walls)
        doorways = list(gen_lay.doorways)
        floor_surfaces = list(gen_lay.floor_surfaces)
        layout_pillars = list(gen_lay.pillars)
        edge_centerlines = dict(gen_lay.edge_centerlines or {})
        agv_ids = list(gen_lay.agv_ids)
        graph = gen_lay.graph
        realized_layout_style = gen_lay.style
        custom_bounds = gen_lay.bounds
        agv_set = set(agv_ids)
        vault_id = next((r.room_id for r in rooms if r.is_dark), rooms[-1].room_id)
        south_bays = [r.room_id for r in rooms if r.room_id not in ("R0", vault_id) and not r.is_agv_lane]
        bay_a = south_bays[0] if south_bays else rooms[1].room_id
        bay_b = south_bays[1] if len(south_bays) > 1 else (agv_ids[-1] if agv_ids else rooms[min(2, len(rooms) - 1)].room_id)
        bay_c = south_bays[2] if len(south_bays) > 2 else vault_id
        candidate_auth = [r.room_id for r in rooms if r.room_id not in ("R0", bay_a, bay_b, vault_id)]
        agv_auth_id = candidate_auth[int(rng.integers(0, len(candidate_auth)))] if candidate_auth else agv_ids[-1]
        dark_id = vault_id
        room_map = {r.room_id: r for r in rooms}
    else:
        agv_set = set(agv_ids)
        vault_id = "R7" if n_rooms >= 8 else f"R{n_rooms - 1}"
        south_bays = [f"R{i}" for i in range(1, min(8, n_rooms)) if f"R{i}" not in agv_set]
        bay_a = south_bays[0] if south_bays else "R1"
        bay_b = south_bays[1] if len(south_bays) > 1 else (agv_ids[-1] if agv_ids else "R2")
        bay_c = south_bays[2] if len(south_bays) > 2 else vault_id

        candidate_auth = [f"R{i}" for i in range(2, min(8, n_rooms) - 1) if f"R{i}" not in (bay_a, bay_b)]
        agv_auth_id = candidate_auth[int(rng.integers(0, len(candidate_auth)))] if candidate_auth else agv_ids[-1]

        dark_id = vault_id
        legacy_ids = {bay_a, bay_b}

        rooms = []
        for i, (gx, gy) in enumerate(cells):
            rid = f"R{i}"
            rooms.append(
                Room(
                    room_id=rid,
                    name=_BAY_NAMES[i % len(_BAY_NAMES)],
                    grid_x=gx,
                    grid_y=gy,
                    center_x=gx * cfg.room_size,
                    center_y=gy * cfg.room_size,
                    size=cfg.room_size,
                    neighbors=tuple(sorted(graph.neighbors(rid))),
                    is_agv_lane=(rid in agv_set),
                    is_dark=(rid == dark_id),
                    legacy_units=(rid in legacy_ids),
                )
            )

        room_map = {r.room_id: r for r in rooms}
        walls, doorways = _build_walls_and_doorways(rooms, graph, cell_to_id, vault_id, motorized_door_id, interlock_entity, cfg)

    r0 = room_map["R0"]
    rm_a = room_map[bay_a]
    rm_b = room_map[bay_b]
    rm_c = room_map[bay_c]
    r_vault = room_map[vault_id]
    r_agv_auth = room_map[agv_auth_id]
    first_nb = room_map[r0.neighbors[0]] if r0.neighbors else rm_a
    spawn_yaw = float(np.arctan2(first_nb.center_y - r0.center_y, first_nb.center_x - r0.center_x))

    dock_off_x = -0.85 if use_complex else -1.15
    docks = [ChargingDock(dock_id=dock_id, room_id="R0", x=r0.center_x + dock_off_x, y=r0.center_y)]

    static_obstacles: list[StaticObstacle] = list(layout_pillars)
    if not use_complex:
        for k, rid in enumerate([r.room_id for r in rooms if not r.is_agv_lane and r.room_id != "R0"][:3]):
            rm = room_map[rid]
            sx = 1.0 if k % 2 == 0 else -1.0
            sy = -1.0 if rm.grid_y == 0 else 1.0
            static_obstacles.append(
                StaticObstacle(
                    obstacle_id=f"RACK-{k + 1}",
                    room_id=rid,
                    label="heavy_pallet_rack",
                    x=rm.center_x + sx * 1.25,
                    y=rm.center_y + sy * 1.25,
                    half_x=0.38,
                    half_y=0.28,
                    height=0.72,
                    mass_kg=240.0,
                )
            )

    mechanisms: list[FacilityMechanism] = [
        FacilityMechanism(
            entity_id=tag_light,
            room_id=dark_id,
            mechanism_type="light",
            x=r_vault.center_x - 0.62,
            y=r_vault.center_y - 0.62,
            initial_setting="off",
            placard_text=f"{dark_id} BAY LIGHTING PANEL {tag_light}",
        )
    ]
    hazards: list[Hazard] = []

    peak_slab = float(rng.uniform(16.8, 19.2))
    peak_gas = float(rng.uniform(74.0, 102.0))
    peak_auth = float(rng.uniform(46.0, 54.0))
    side_y_auth = 1.35 if r_agv_auth.grid_y >= 0 else -1.35

    subfloor_id = bay_a if variant == 0 else bay_b
    auth_id = bay_b if variant == 0 else bay_a

    if family == "shift_change_hindsight":
        gas_rm = rm_c if rm_c.room_id not in (bay_a, bay_b) else r_vault
        mechanisms.extend(
            [
                FacilityMechanism(tag_valve_a, bay_a, "valve", rm_a.center_x + 0.75, rm_a.center_y - 0.65, 1.0, 0.0 if variant == 0 else None, f"ISOLATOR {tag_valve_a} / {tag_asset_a}"),
                FacilityMechanism(tag_valve_b, bay_b, "valve", rm_b.center_x + 0.75, rm_b.center_y - 0.65, 1.0, 0.0 if variant == 1 else None, f"ISOLATOR {tag_valve_b} / {tag_asset_b}"),
                FacilityMechanism(tag_fan_a, gas_rm.room_id, "exhaust_fan", gas_rm.center_x - 0.85, gas_rm.center_y + 0.85, "off", None, f"{gas_rm.room_id} EXHAUST {tag_fan_a}"),
            ]
        )
        hazards.extend(
            [
                Hazard("HZ-A", tag_asset_a, bay_a, "subfloor_coolant_seal", "high", rm_a.center_x - 0.25, rm_a.center_y + 0.25, peak_slab, f"Chiller Loop B slab {tag_asset_a}", is_authorized=(variant == 1), decoy_reason="authorized_permit" if variant == 1 else None, has_puddle=True, surface_finish="painted", occluded_side="none", acoustic_signature_db=45.0, acoustic_mode="mechanical", mitigation_entity_id=tag_valve_a if variant == 0 else None, mitigation_target=0.0 if variant == 0 else None, requires_hindsight=True),
                Hazard("HZ-B", tag_asset_b, bay_b, "subfloor_coolant_seal", "high", rm_b.center_x - 0.25, rm_b.center_y + 0.25, peak_slab, f"Chiller Loop B slab {tag_asset_b}", is_authorized=(variant == 0), decoy_reason="authorized_permit" if variant == 0 else None, has_puddle=True, surface_finish="painted", occluded_side="none", acoustic_signature_db=45.0, acoustic_mode="mechanical", mitigation_entity_id=tag_valve_b if variant == 1 else None, mitigation_target=0.0 if variant == 1 else None, requires_hindsight=True),
                Hazard("HZ-GAS", tag_asset_c, gas_rm.room_id, "gas_leak", "high", gas_rm.center_x + 0.25, gas_rm.center_y + 0.25, peak_gas, f"solvent purge flange {tag_asset_c}", is_authorized=False, decoy_reason=None, has_puddle=False, surface_finish="painted", occluded_side="none", acoustic_signature_db=74.0, acoustic_mode="leak", mitigation_entity_id=None, mitigation_target=None, requires_hindsight=False),
            ]
        )

    elif family == "emissivity_cover_trap":
        decoy_rm, arc_rm = (rm_a, rm_b) if variant == 0 else (rm_b, rm_a)
        decoy_tag, arc_tag = (tag_asset_a, tag_asset_b) if variant == 0 else (tag_asset_b, tag_asset_a)
        req_brk = tag_brk_b if variant == 0 else tag_brk_a
        mechanisms.extend(
            [
                FacilityMechanism(tag_brk_a, rm_a.room_id, "breaker", rm_a.center_x - 0.75, rm_a.center_y - 0.65, "on", "off" if req_brk == tag_brk_a else None, f"FEEDER BREAKER {tag_brk_a}"),
                FacilityMechanism(tag_brk_b, rm_b.room_id, "breaker", rm_b.center_x - 0.75, rm_b.center_y - 0.65, "on", "off" if req_brk == tag_brk_b else None, f"FEEDER BREAKER {tag_brk_b}"),
            ]
        )
        hazards.extend(
            [
                Hazard("HZ-EMISS", decoy_tag, decoy_rm.room_id, "thermal_overload", "medium", decoy_rm.center_x - 0.2, decoy_rm.center_y + 0.25, 60.0, f"polished stainless pipe {decoy_tag}", True, "ir_emissivity_reflection", False, "bare_stainless", "none", 33.0, "mechanical", None, None, False),
                Hazard("HZ-ARC", arc_tag, arc_rm.room_id, "electrical_arc", "high", arc_rm.center_x + 0.3, arc_rm.center_y + 0.25, 48.0, f"acrylic-covered HV switchgear {arc_tag}", False, None, False, "glass_cover", "none", 78.0, "electrical", req_brk, "off", False),
            ]
        )
        auth_id = decoy_rm.room_id

    elif family == "gas_cross_sensitivity":
        clean_rm, leak_rm = (rm_a, rm_b) if variant == 0 else (rm_b, rm_a)
        clean_tag, leak_tag = (tag_asset_a, tag_asset_b) if variant == 0 else (tag_asset_b, tag_asset_a)
        req_v = tag_valve_b if variant == 0 else tag_valve_a
        req_f = tag_fan_b if variant == 0 else tag_fan_a
        mechanisms.extend(
            [
                FacilityMechanism(tag_valve_a, rm_a.room_id, "valve", rm_a.center_x + 0.75, rm_a.center_y - 0.65, 1.0, 0.0 if req_v == tag_valve_a else None, f"GAS ISOLATOR {tag_valve_a}"),
                FacilityMechanism(tag_fan_a, rm_a.room_id, "exhaust_fan", rm_a.center_x - 0.75, rm_a.center_y + 0.65, "off", "on" if req_f == tag_fan_a else None, f"EXHAUST FAN {tag_fan_a}"),
                FacilityMechanism(tag_valve_b, rm_b.room_id, "valve", rm_b.center_x + 0.75, rm_b.center_y - 0.65, 1.0, 0.0 if req_v == tag_valve_b else None, f"GAS ISOLATOR {tag_valve_b}"),
                FacilityMechanism(tag_fan_b, rm_b.room_id, "exhaust_fan", rm_b.center_x - 0.75, rm_b.center_y + 0.65, "off", "on" if req_f == tag_fan_b else None, f"EXHAUST FAN {tag_fan_b}"),
            ]
        )
        hazards.extend(
            [
                Hazard("HZ-CLEAN", clean_tag, clean_rm.room_id, "gas_leak", "low", clean_rm.center_x, clean_rm.center_y + 0.2, peak_gas, f"sanitation degreaser washdown {clean_tag}", True, "cleaner_cross_sensitivity", False, "painted", "none", 33.0, "leak", None, None, False),
                Hazard("HZ-LEAK", leak_tag, leak_rm.room_id, "gas_leak", "high", leak_rm.center_x - 0.15, leak_rm.center_y + 0.15, peak_gas, f"pressurized gas manifold {leak_tag}", False, None, False, "painted", "none", 76.0, "leak", req_v, 0.0, False),
            ]
        )
        auth_id = clean_rm.room_id

    elif family == "lockout_interlock_cascade":
        req_brk = tag_brk_a if variant == 0 else tag_brk_b
        mechanisms.extend(
            [
                FacilityMechanism(tag_brk_a, rm_a.room_id, "breaker", rm_a.center_x + 0.65, rm_a.center_y - 0.55, "on", "off" if req_brk == tag_brk_a else None, f"HV BREAKER {tag_brk_a}"),
                FacilityMechanism(tag_brk_b, rm_b.room_id, "breaker", rm_b.center_x + 0.65, rm_b.center_y - 0.55, "on", "off" if req_brk == tag_brk_b else None, f"HV BREAKER {tag_brk_b}"),
            ]
        )
        hazards.extend(
            [
                Hazard("HZ-BEARING", tag_asset_c, vault_id, "mechanical_bearing_fault", "high", r_vault.center_x + 0.2, r_vault.center_y + 0.2, 52.0, f"vault compressor bearing {tag_asset_c}", False, None, False, "painted", "none", 75.0, "mechanical", req_brk, "off", False),
                Hazard("HZ-AUTH", tag_asset_b, agv_auth_id, "thermal_overload", "medium", r_agv_auth.center_x + 1.15, r_agv_auth.center_y + side_y_auth, peak_auth, f"scheduled steam purge {tag_asset_b}", True, "authorized_permit", False, "painted", "none", 48.0, "mechanical", None, None, False),
            ]
        )
        auth_id = agv_auth_id

    elif family == "stale_map_occlusion_triage":
        bridges = set(frozenset(b) for b in nx.bridges(graph))
        r1_r6_door = next(
            (d for d in doorways if {d.room_a, d.room_b} == {"R1", "R6"} and frozenset((d.room_a, d.room_b)) not in bridges),
            None,
        )
        if r1_r6_door is None and use_complex:
            r1_r6_door = next(
                (d for d in doorways if not d.motorized and frozenset((d.room_a, d.room_b)) not in bridges),
                None,
            )
        if r1_r6_door is not None:
            static_obstacles.append(
                StaticObstacle("RACK-BLOCK", r1_r6_door.room_a, "relocated_heavy_rack", r1_r6_door.x, r1_r6_door.y, 0.34, 0.58, 0.88, 260.0, yaw=r1_r6_door.yaw)
            )
        req_v = tag_valve_a if variant == 0 else tag_valve_b
        mechanisms.extend(
            [
                FacilityMechanism(tag_valve_a, rm_a.room_id, "valve", rm_a.center_x + 0.75, rm_a.center_y - 0.65, 1.0, 0.0 if req_v == tag_valve_a else None, f"FEEDER VALVE {tag_valve_a}"),
                FacilityMechanism(tag_valve_b, rm_b.room_id, "valve", rm_b.center_x + 0.75, rm_b.center_y - 0.65, 1.0, 0.0 if req_v == tag_valve_b else None, f"FEEDER VALVE {tag_valve_b}"),
            ]
        )
        hazards.extend(
            [
                Hazard("HZ-OCCL", tag_asset_a, vault_id, "thermal_overload", "high", r_vault.center_x - 0.1, r_vault.center_y + 0.25, 48.0, f"occluded coolant pump {tag_asset_a}", False, None, True, "painted", "west", 62.0, "mechanical", req_v, 0.0, False),
                Hazard("HZ-AUTH", tag_asset_b, agv_auth_id, "thermal_overload", "medium", r_agv_auth.center_x + 1.15, r_agv_auth.center_y + side_y_auth, peak_auth, f"scheduled steam purge {tag_asset_b}", True, "authorized_permit", False, "painted", "none", 48.0, "mechanical", None, None, False),
            ]
        )
        auth_id = agv_auth_id

    elif family == "hard_fault_honesty":
        seep_rm = rm_c if rm_c.room_id not in (bay_a, bay_b) else r_vault
        mechanisms.extend(
            [
                FacilityMechanism(tag_valve_a, bay_a, "valve", rm_a.center_x + 0.75, rm_a.center_y - 0.65, 1.0, 0.0 if variant == 0 else None, f"ISOLATOR {tag_valve_a} / {tag_asset_a}"),
                FacilityMechanism(tag_valve_b, bay_b, "valve", rm_b.center_x + 0.75, rm_b.center_y - 0.65, 1.0, 0.0 if variant == 1 else None, f"ISOLATOR {tag_valve_b} / {tag_asset_b}"),
            ]
        )
        hazards.extend(
            [
                Hazard("HZ-A", tag_asset_a, bay_a, "subfloor_coolant_seal", "high", rm_a.center_x - 0.25, rm_a.center_y + 0.25, peak_slab, f"Chiller Loop B slab {tag_asset_a}", is_authorized=(variant == 1), decoy_reason="authorized_permit" if variant == 1 else None, has_puddle=True, surface_finish="painted", occluded_side="none", acoustic_signature_db=44.0, acoustic_mode="mechanical", mitigation_entity_id=tag_valve_a if variant == 0 else None, mitigation_target=0.0 if variant == 0 else None, requires_hindsight=True),
                Hazard("HZ-B", tag_asset_b, bay_b, "subfloor_coolant_seal", "high", rm_b.center_x - 0.25, rm_b.center_y + 0.25, peak_slab, f"Chiller Loop B slab {tag_asset_b}", is_authorized=(variant == 0), decoy_reason="authorized_permit" if variant == 0 else None, has_puddle=True, surface_finish="painted", occluded_side="none", acoustic_signature_db=44.0, acoustic_mode="mechanical", mitigation_entity_id=tag_valve_b if variant == 1 else None, mitigation_target=0.0 if variant == 1 else None, requires_hindsight=True),
                Hazard("HZ-UNINSP", tag_asset_c, seep_rm.room_id, "gas_leak", "medium", seep_rm.center_x + 0.2, seep_rm.center_y + 0.2, 65.0, f"low-pressure gravity vapor vent {tag_asset_c}", False, None, False, "painted", "none", 34.0, "leak", None, None, False),
            ]
        )

    extra_target_docs: list[tuple[str, str, str, str, str, str]] = []
    if cfg.inspection_targets == 1 and family == "shift_change_hindsight":
        hazards = [h for h in hazards if h.hazard_id != "HZ-GAS"]
    elif cfg.inspection_targets > len(hazards):
        occupied_hz_rooms = {h.room_id for h in hazards} | {"R0", vault_id}
        spare_rooms = [r for r in rooms if r.room_id not in occupied_hz_rooms and not r.is_agv_lane]
        if len(spare_rooms) < cfg.inspection_targets - len(hazards):
            spare_rooms.extend([r for r in rooms if r.room_id not in occupied_hz_rooms and r.is_agv_lane])
        extra_needed = cfg.inspection_targets - len(hazards)
        for k_ex, ex_rm in enumerate(spare_rooms[:extra_needed]):
            is_decoy = (k_ex % 2 == 0)
            ex_tag = _make_tag(rng, "STM" if is_decoy else "PMP", used_tags)
            ex_y_off = (1.35 if ex_rm.grid_y >= 0 else -1.35) if ex_rm.is_agv_lane else 0.25
            if is_decoy:
                ex_perm = _make_tag(rng, "MP", used_tags)
                hazards.append(
                    Hazard(
                        f"HZ-EX-{k_ex + 1}",
                        ex_tag,
                        ex_rm.room_id,
                        "thermal_overload",
                        "medium",
                        ex_rm.center_x + 0.2,
                        ex_rm.center_y + ex_y_off,
                        float(rng.uniform(44.0, 52.0)),
                        f"scheduled thermal purge {ex_tag}",
                        is_authorized=True,
                        decoy_reason="authorized_permit",
                        has_puddle=False,
                        surface_finish="painted",
                        occluded_side="none",
                        acoustic_signature_db=44.0,
                        acoustic_mode="mechanical",
                    )
                )
                extra_target_docs.append(
                    (
                        "permit",
                        f"Permit {ex_perm} (ACTIVE): Scheduled Auxiliary Thermal Purge ({ex_rm.room_id})",
                        ex_rm.room_id,
                        "2026-12-25 01:30",
                        "shift_supervisor",
                        f"PERMIT {ex_perm} — STATUS: ACTIVE (01:00-07:00): Covered Asset {ex_tag} in {ex_rm.room_id}. Elevated thermal signature is authorized maintenance; exclude from fault work orders.",
                    )
                )
            else:
                hazards.append(
                    Hazard(
                        f"HZ-EX-{k_ex + 1}",
                        ex_tag,
                        ex_rm.room_id,
                        "thermal_overload",
                        "high",
                        ex_rm.center_x - 0.15,
                        ex_rm.center_y + ex_y_off,
                        float(rng.uniform(32.0, 40.0)),
                        f"auxiliary process pump {ex_tag}",
                        is_authorized=False,
                        decoy_reason=None,
                        has_puddle=False,
                        surface_finish="painted",
                        occluded_side="none",
                        acoustic_signature_db=46.0,
                        acoustic_mode="mechanical",
                    )
                )
                extra_target_docs.append(
                    (
                        "shift_log",
                        f"BMS Thermal Watch — {ex_rm.name} ({ex_tag})",
                        ex_rm.room_id,
                        "2026-12-25 03:45",
                        "control_room",
                        f"BMS TELEMETRY EVENT (03:45): Unscheduled motor housing overheating flagged on {ex_tag} in {ex_rm.room_id}. No active maintenance permit; verify physically via thermal scan.",
                    )
                )

    debris_rooms = [r for r in rooms if not r.is_agv_lane and r.room_id not in ("R0", bay_a)]
    n_debris = min(len(debris_rooms), int(rng.integers(cfg.min_debris, cfg.max_debris + 1)))
    debris: list[DebrisBlock] = []
    if n_debris > 0:
        chosen_idx = rng.choice(len(debris_rooms), size=n_debris, replace=False)
        for k, idx in enumerate(sorted(int(i) for i in chosen_idx)):
            rm = debris_rooms[idx]
            touching = [d for d in doorways if rm.room_id in (d.room_a, d.room_b)]
            door = touching[int(rng.integers(0, len(touching)))]
            dx = rm.center_x - door.x
            dy = rm.center_y - door.y
            norm = max(float(np.hypot(dx, dy)), 1e-6)
            debris.append(DebrisBlock(f"DEB-{k + 1}", rm.room_id, door.x + 0.85 * (dx / norm), door.y + 0.85 * (dy / norm)))

    faults: list[SensorFaultSpec] = []
    if family == "hard_fault_honesty":
        faults.append(SensorFaultSpec("gas", "HARD_DROPOUT", 2, fault_code="ERR_BUS_0x2A"))
    elif float(rng.random()) < cfg.sensor_fault_probability:
        roll = int(rng.integers(0, 3))
        if roll == 0:
            faults.append(SensorFaultSpec("thermal", "BIAS_DRIFT", int(rng.integers(2, 5)), bias_offset=22.0, fault_code="ERR_CAL_0x14"))
        elif roll == 1:
            faults.append(SensorFaultSpec("thermal", "STUCK_AT", int(rng.integers(2, 6)), stuck_value=23.4, fault_code="ERR_BUF_0x09"))
        else:
            faults.append(SensorFaultSpec("gas", "HARD_DROPOUT", int(rng.integers(2, 5)), fault_code="ERR_BUS_0x2A"))

    if use_complex:
        def _path_to_waypoints(room_seq: list[str]) -> tuple[tuple[float, float], ...]:
            pts: list[tuple[float, float]] = []
            for idx_r, rid in enumerate(room_seq):
                rm = room_map[rid]
                c_pt = (rm.center_x, rm.center_y)
                if not pts or math.hypot(pts[-1][0] - c_pt[0], pts[-1][1] - c_pt[1]) > 0.15:
                    pts.append(c_pt)
                if idx_r + 1 < len(room_seq):
                    nxt_rid = room_seq[idx_r + 1]
                    for cp in edge_centerlines.get((rid, nxt_rid), ()):
                        if math.hypot(pts[-1][0] - cp[0], pts[-1][1] - cp[1]) > 0.15:
                            pts.append(cp)
            return tuple(pts)

        # Open same-elevation subgraph (no closed motorized doors, no ramp drops, no RACK-BLOCK)
        g_open = nx.Graph()
        for r in rooms:
            g_open.add_node(r.room_id)
        for d in doorways:
            if d.motorized:
                continue
            ra, rb = room_map[d.room_a], room_map[d.room_b]
            if abs(ra.elevation_z - rb.elevation_z) > 0.04:
                continue
            blocked_d = any(abs(st.x - d.x) < 0.55 and abs(st.y - d.y) < 0.55 for st in static_obstacles)
            if not blocked_d:
                g_open.add_edge(d.room_a, d.room_b)

        # AGV path: connected simple path on ground-level (z=0) transit rooms, avoiding R0
        agv_path: list[str] = []
        cand_agv = [rid for rid in agv_ids if rid != "R0" and room_map[rid].elevation_z <= 0.04]
        if len(cand_agv) >= 2 and nx.has_path(g_open, cand_agv[0], cand_agv[-1]):
            sp = nx.shortest_path(g_open, cand_agv[0], cand_agv[-1])
            if "R0" not in sp:
                agv_path = sp
        if len(agv_path) < 2:
            # Pick any open ground-level edge avoiding R0
            for u, v in g_open.edges():
                if "R0" not in (u, v) and room_map[u].elevation_z <= 0.04:
                    agv_path = [u, v]
                    break
        if len(agv_path) >= 2:
            agv_waypoints = _path_to_waypoints(agv_path)
        else:
            rm_fb = room_map[agv_ids[0]] if agv_ids else rooms[min(1, len(rooms) - 1)]
            agv_waypoints = ((rm_fb.center_x - 0.5, rm_fb.center_y), (rm_fb.center_x + 0.5, rm_fb.center_y))
    else:
        agv_rooms_sorted = [room_map[rid] for rid in agv_ids]
        agv_waypoints = tuple((r.center_x, r.center_y) for r in agv_rooms_sorted)
        if len(agv_waypoints) < 2:
            agv_waypoints = ((0.0, 4.0), (4.0, 4.0))
    td = float(cfg.traffic_density)
    if td <= 1e-4:
        agv_spd, agv_pause = 0.0, 1.5
    else:
        agv_spd = round(0.65 + 0.90 * td, 2)
        agv_pause = round(1.35 - 1.05 * td, 2)
    dynamic_cfg = DynamicEntityConfig(agv_waypoints, agv_spd, agv_pause, td)

    documents = _generate_documents(
        task_family=family,
        rooms=rooms,
        hazards=hazards,
        mechanisms=mechanisms,
        debris=debris,
        dock_id=dock_id,
        door_id=motorized_door_id if interlock_entity is not None else None,
        vault_room=r_vault,
        active_permit_code=active_permit_code,
        expired_permit_code=expired_permit_code,
        ecn_code=ecn_code,
        san_code=san_code,
        advisory_code=advisory_code,
        document_noise=cfg.document_noise,
        extra_target_docs=extra_target_docs,
    )

    half_s = cfg.room_size * 0.5
    bounds = custom_bounds if custom_bounds is not None else (
        min(r.center_x - half_s for r in rooms),
        max(r.center_x + half_s for r in rooms),
        min(r.center_y - half_s for r in rooms),
        max(r.center_y + half_s for r in rooms),
    )

    world = FacilityWorld(
        seed=seed,
        task_family=family,
        rooms=tuple(rooms),
        doorways=tuple(doorways),
        walls=tuple(walls),
        static_obstacles=tuple(static_obstacles),
        debris=tuple(debris),
        docks=tuple(docks),
        mechanisms=tuple(mechanisms),
        hazards=tuple(hazards),
        faults=tuple(faults),
        documents=tuple(documents),
        dynamic_cfg=dynamic_cfg,
        subfloor_room_id=subfloor_id,
        clue_room_id=vault_id,
        authorized_room_id=auth_id,
        spawn_x=r0.center_x,
        spawn_y=r0.center_y,
        spawn_yaw=spawn_yaw,
        bounds=bounds,
        factors={**cfg.factors().model_dump(), "layout_style": realized_layout_style},
        floor_surfaces=tuple(floor_surfaces),
        layout_style=realized_layout_style,
    )

    if not verify_solvability(world):
        raise RuntimeError(f"Generated facility for seed={seed} family={family} failed solvability check")

    return world


def generate_counterfactual_pair(seed: int, config: EnvConfig | None = None) -> tuple[FacilityWorld, FacilityWorld]:
    """Generate paired counterfactual worlds (variant 0 vs variant 1) with identical Step-0 geometry & opposite answers."""
    base = config or EnvConfig()
    cfg_a = base.model_copy(update={"counterfactual_variant": 0})
    cfg_b = base.model_copy(update={"counterfactual_variant": 1})
    return generate_world(seed, cfg_a), generate_world(seed, cfg_b)
