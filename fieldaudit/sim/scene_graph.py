"""Persistent hierarchical semantic scene graph (SayPlan + Talk Like a Graph)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fieldaudit.constants import BATTERY_COSTS
from fieldaudit.sim.navigator import layout_drive_energy_scale
from fieldaudit.world.types import FacilityWorld, Room

if TYPE_CHECKING:
    from fieldaudit.sim.controller import SimController

MapPriorMode = Literal["full", "partial", "unmapped"]
EdgeAccess = Literal["open", "closed_door", "blocked", "unknown"]

ZONE_ORDER: tuple[str, ...] = (
    "Zone_Entry",
    "Zone_Process_Bays",
    "Zone_AGV_Corridor",
    "Zone_Vault",
)


def zone_for_room(room: Room) -> str:
    if room.room_id == "R0":
        return "Zone_Entry"
    if room.is_agv_lane:
        return "Zone_AGV_Corridor"
    if room.is_dark:
        return "Zone_Vault"
    return "Zone_Process_Bays"


@dataclass
class SceneItem:
    item_id: str
    kind: str
    room_id: str
    x: float
    y: float
    state: str | float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.item_id,
            "kind": self.kind,
            "room": self.room_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
        }
        if self.state is not None:
            out["state"] = self.state
        return out


@dataclass
class SceneRoomNode:
    room_id: str
    name: str
    zone_id: str
    known: bool = False
    visited: bool = False
    expanded: bool = False
    tags: set[str] = field(default_factory=set)
    items: dict[str, SceneItem] = field(default_factory=dict)


@dataclass
class SceneEdge:
    room_a: str
    room_b: str
    distance_m: float
    est_battery_pct: float
    est_time_s: float
    known: bool = False
    door_id: str | None = None
    motorized: bool = False
    accessibility: EdgeAccess = "open"
    blocker_id: str | None = None

    def other(self, rid: str) -> str:
        return self.room_b if rid == self.room_a else self.room_a

    def key(self) -> tuple[str, str]:
        return (self.room_a, self.room_b)

    def label(self) -> str:
        return f"{self.room_a}-{self.room_b}"


class SemanticSceneGraph:
    """Persistent SayPlan-style hierarchical scene graph with Talk-Like-a-Graph incident encoding."""

    PERCEPTION_RANGE_M = 2.65
    BATT_PCT_PER_M_OPERATING = 1.80
    BATT_PCT_PER_M_RESTRICTED = 1.38
    SPEED_MPS_OPERATING = 1.05
    SPEED_MPS_RESTRICTED = 0.56

    def __init__(self, world: FacilityWorld, prior_mode: MapPriorMode = "full") -> None:
        self.world = world
        self.prior_mode: MapPriorMode = prior_mode
        self.battery_scale: float = 1.0

        self.rooms: dict[str, SceneRoomNode] = {}
        self.edges: dict[tuple[str, str], SceneEdge] = {}
        self._init_graph()

    def _edge_key(self, a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def _init_graph(self) -> None:
        docks_by_room: dict[str, list[str]] = {}
        for dk in self.world.docks:
            docks_by_room.setdefault(dk.room_id, []).append(dk.dock_id)

        for r in self.world.rooms:
            node = SceneRoomNode(
                room_id=r.room_id,
                name=r.name,
                zone_id=zone_for_room(r),
                known=False,
                visited=(r.room_id == "R0"),
                expanded=False,
            )
            self.rooms[r.room_id] = node

        bc = BATTERY_COSTS
        layout_e_scale = layout_drive_energy_scale(self.world)
        for d in self.world.doorways:
            ra = self.world.room_map[d.room_a]
            rb = self.world.room_map[d.room_b]
            dist = round(math.hypot(rb.center_x - ra.center_x, rb.center_y - ra.center_y), 2)
            half_d = dist * 0.5
            op_d = (0.0 if ra.is_agv_lane else half_d) + (0.0 if rb.is_agv_lane else half_d)
            re_d = (half_d if ra.is_agv_lane else 0.0) + (half_d if rb.is_agv_lane else 0.0)
            if ra.is_agv_lane and rb.is_agv_lane:
                detour, turn_cost = bc.est_detour_agv_lane, 2.2 * bc.est_restr_turn_pct_per_rad
            elif ra.is_agv_lane or rb.is_agv_lane:
                detour, turn_cost = bc.est_detour_agv_mixed, 1.57 * 0.5 * (bc.est_op_turn_pct_per_rad + bc.est_restr_turn_pct_per_rad)
            else:
                detour, turn_cost = bc.est_detour_normal, 0.785 * bc.est_op_turn_pct_per_rad
            raw_batt = ((op_d * bc.est_op_pct_per_m + re_d * bc.est_restr_pct_per_m) * detour + turn_cost + bc.est_base_overhead_pct) * layout_e_scale
            batt = round(raw_batt * bc.est_safety_margin, 1)
            restricted = ra.is_agv_lane or rb.is_agv_lane
            t_sec = round((dist * detour) / (self.SPEED_MPS_RESTRICTED if restricted else self.SPEED_MPS_OPERATING), 1)
            access: EdgeAccess = "unknown"
            key = self._edge_key(d.room_a, d.room_b)
            self.edges[key] = SceneEdge(
                room_a=key[0],
                room_b=key[1],
                distance_m=dist,
                est_battery_pct=batt,
                est_time_s=t_sec,
                known=False,
                door_id=d.door_id if d.motorized else None,
                motorized=d.motorized,
                accessibility=access,
                blocker_id=None,
            )

        if self.prior_mode == "full":
            for r in self.world.rooms:
                self._mark_room_known(r.room_id, include_commissioned_tags=True)
            for edge in self.edges.values():
                edge.known = True
        elif self.prior_mode == "partial":
            dist_from_r0 = self._bfs_hops("R0")
            ordered = sorted(self.world.rooms, key=lambda r: (dist_from_r0.get(r.room_id, 99), r.room_id))
            keep_n = max(3, len(ordered) // 2)
            documented = {r.room_id for r in ordered[:keep_n]}
            for rid in documented:
                self._mark_room_known(rid, include_commissioned_tags=True)
            for key, edge in self.edges.items():
                if key[0] in documented and key[1] in documented:
                    edge.known = True
            self._reveal_adjacent_from("R0")
        else:
            self._mark_room_known("R0", include_commissioned_tags=True)
            self._reveal_adjacent_from("R0")

        for dk in self.world.docks:
            if self.rooms[dk.room_id].known:
                self.rooms[dk.room_id].items[dk.dock_id] = SceneItem(
                    item_id=dk.dock_id,
                    kind="dock",
                    room_id=dk.room_id,
                    x=dk.x,
                    y=dk.y,
                    state="available",
                )

    def _bfs_hops(self, start: str) -> dict[str, int]:
        dist: dict[str, int] = {start: 0}
        q = [start]
        idx = 0
        while idx < len(q):
            u = q[idx]
            idx += 1
            for nb in self.world.room_map[u].neighbors:
                if nb not in dist:
                    dist[nb] = dist[u] + 1
                    q.append(nb)
        return dist

    def _mark_room_known(self, room_id: str, *, include_commissioned_tags: bool = False) -> bool:
        node = self.rooms[room_id]
        was_known = node.known
        node.known = True
        if include_commissioned_tags:
            r = self.world.room_map[room_id]
            if r.is_agv_lane:
                node.tags.add("AGV")
            if r.is_dark:
                node.tags.add("dark")
            for dk in self.world.docks:
                if dk.room_id == room_id:
                    node.tags.add(f"dock:{dk.dock_id}")
        return not was_known

    def _reveal_adjacent_from(self, room_id: str) -> tuple[list[str], list[str]]:
        new_rooms: list[str] = []
        new_edges: list[str] = []
        r = self.world.room_map[room_id]
        for nb_id in r.neighbors:
            if self._mark_room_known(nb_id, include_commissioned_tags=False):
                new_rooms.append(nb_id)
            key = self._edge_key(room_id, nb_id)
            edge = self.edges.get(key)
            if edge is not None and not edge.known:
                edge.known = True
                new_edges.append(edge.label())
        return new_rooms, new_edges

    def _is_room_lit(self, room_id: str, controller: SimController) -> bool:
        rm = self.world.room_map[room_id]
        if not rm.is_dark:
            return True
        return any(
            m.mechanism_type == "light"
            and m.room_id == room_id
            and controller.mechanism_states.get(m.entity_id) == "on"
            for m in self.world.mechanisms
        )

    def observe(
        self,
        room_ids: list[str],
        controller: SimController,
    ) -> dict[str, Any]:
        """Incrementally update known rooms, edges, accessibility, and lit-bay items; return newly discovered deltas."""
        new_rooms: list[str] = []
        new_edges: list[str] = []
        access_changes: list[dict[str, Any]] = []
        new_items: list[dict[str, Any]] = []
        dark_rooms_entered: list[str] = []

        rx, ry, _ = controller._true_xy_yaw()

        for rid in room_ids:
            if rid not in self.rooms:
                continue
            node = self.rooms[rid]
            if self._mark_room_known(rid, include_commissioned_tags=True):
                new_rooms.append(rid)
            first_visit = not node.visited
            node.visited = True
            nr, ne = self._reveal_adjacent_from(rid)
            new_rooms.extend(nr)
            new_edges.extend(ne)

            for dk in self.world.docks:
                if dk.room_id == rid and dk.dock_id not in node.items:
                    item = SceneItem(dk.dock_id, "dock", rid, dk.x, dk.y, "available")
                    node.items[dk.dock_id] = item
                    new_items.append(item.to_dict())

            lit = self._is_room_lit(rid, controller)
            if not lit:
                if first_visit or rid == self.world.room_at(rx, ry):
                    if rid not in dark_rooms_entered:
                        dark_rooms_entered.append(rid)
            else:
                for mech in self.world.mechanisms:
                    if mech.room_id != rid:
                        continue
                    cur_state = controller.mechanism_states.get(mech.entity_id, mech.initial_setting)
                    existing = node.items.get(mech.entity_id)
                    if existing is None:
                        item = SceneItem(mech.entity_id, mech.mechanism_type, rid, mech.x, mech.y, cur_state)
                        node.items[mech.entity_id] = item
                        new_items.append(item.to_dict())
                    else:
                        existing.state = cur_state

            for d in self.world.doorways:
                if rid not in (d.room_a, d.room_b):
                    continue
                key = self._edge_key(d.room_a, d.room_b)
                edge = self.edges[key]
                if not edge.known:
                    edge.known = True
                    new_edges.append(edge.label())

                if d.motorized and d.door_id:
                    is_open = controller.door_states.get(d.door_id) == "open"
                    new_access: EdgeAccess = "open" if is_open else "closed_door"
                    new_blk = None if is_open else d.door_id
                    if edge.accessibility != new_access:
                        edge.accessibility = new_access
                        edge.blocker_id = new_blk
                        access_changes.append({"edge": edge.label(), "status": new_access, "by": d.door_id})
                    door_item = node.items.get(d.door_id)
                    door_state = "open" if is_open else "closed"
                    if door_item is None:
                        item = SceneItem(d.door_id, "motorized_door", rid, d.x, d.y, door_state)
                        node.items[d.door_id] = item
                        new_items.append(item.to_dict())
                    else:
                        door_item.state = door_state
                else:
                    blocked_obs = None
                    for st_obs in self.world.static_obstacles:
                        if abs(st_obs.x - d.x) < 0.45 and abs(st_obs.y - d.y) < 0.45:
                            seen = st_obs.obstacle_id in controller.navigator._known_static_ids
                            if not seen and math.hypot(st_obs.x - rx, st_obs.y - ry) <= self.PERCEPTION_RANGE_M:
                                seen = controller._has_line_of_sight(rx, ry, st_obs.x, st_obs.y)
                            if seen:
                                blocked_obs = st_obs
                                break
                    if blocked_obs is not None:
                        if edge.accessibility != "blocked":
                            edge.accessibility = "blocked"
                            edge.blocker_id = blocked_obs.obstacle_id
                            access_changes.append(
                                {"edge": edge.label(), "status": "blocked", "by": blocked_obs.obstacle_id}
                            )
                    elif lit and edge.accessibility == "unknown":
                        edge.accessibility = "open"

        for st_obs in self.world.static_obstacles:
            seen = st_obs.obstacle_id in controller.navigator._known_static_ids
            if not seen and math.hypot(st_obs.x - rx, st_obs.y - ry) <= self.PERCEPTION_RANGE_M:
                seen = controller._has_line_of_sight(rx, ry, st_obs.x, st_obs.y)
            if seen:
                obs_rm = self.world.room_at(st_obs.x, st_obs.y)
                if obs_rm in self.rooms and st_obs.obstacle_id not in self.rooms[obs_rm].items:
                    item = SceneItem(st_obs.obstacle_id, st_obs.label, obs_rm, st_obs.x, st_obs.y)
                    self.rooms[obs_rm].items[st_obs.obstacle_id] = item
                    new_items.append(item.to_dict())

        for deb in self.world.debris:
            bx, by = controller.debris_xy(deb.debris_id, deb.x, deb.y)
            seen = deb.debris_id in controller.navigator._known_debris
            if not seen and math.hypot(bx - rx, by - ry) <= self.PERCEPTION_RANGE_M:
                seen = controller._has_line_of_sight(rx, ry, bx, by)
            if seen:
                deb_rm = self.world.room_at(bx, by)
                if deb_rm in self.rooms:
                    existing = self.rooms[deb_rm].items.get(deb.debris_id)
                    if existing is None:
                        item = SceneItem(deb.debris_id, "movable_crate", deb_rm, bx, by, f"{deb.mass:.1f}kg")
                        self.rooms[deb_rm].items[deb.debris_id] = item
                        new_items.append(item.to_dict())
                    else:
                        existing.x, existing.y = bx, by

        return {
            "rooms": sorted(set(new_rooms)),
            "connections": sorted(set(new_edges)),
            "accessibility_changes": access_changes,
            "items": new_items,
            "dark_rooms_entered": dark_rooms_entered,
        }

    def sync_mechanism_state(self, entity_id: str, new_state: str | float) -> None:
        """Keep persistent scene graph in sync after operate_mechanism actuates a door or fixture."""
        for edge in self.edges.values():
            if edge.door_id == entity_id:
                edge.accessibility = "open" if new_state == "open" else "closed_door"
                edge.blocker_id = None if new_state == "open" else entity_id
        for node in self.rooms.values():
            if entity_id in node.items:
                node.items[entity_id].state = new_state

    def resolve_semantic_target(self, target_ref: str) -> tuple[str, float, float, str] | None:
        """Resolve a semantic destination strictly against KNOWN rooms and DISCOVERED items.

        Returns (kind, x, y, canonical_label) or None if unknown/undiscovered.
        """
        raw = target_ref.strip()
        if not raw:
            return None
        low = raw.lower()

        rm = self.world.resolve_room(raw)
        if rm is not None:
            if self.rooms[rm.room_id].known:
                return ("room", rm.center_x, rm.center_y, rm.room_id)
            return None

        for node in self.rooms.values():
            if not node.known:
                continue
            for item in node.items.values():
                if item.item_id.lower() == low:
                    return ("item", item.x, item.y, item.item_id)
        return None

    def format_collapsed_overview(self, *, include_header: bool = True) -> str:
        """Render SayPlan-style collapsed hierarchical zone summary over KNOWN nodes only."""
        known_rooms = [n for n in self.rooms.values() if n.known]
        lines: list[str] = []
        if include_header:
            lines.append(f"Map (prior={self.prior_mode} | known_rooms={len(known_rooms)}):")
        for zid in ZONE_ORDER:
            z_nodes = [n for n in known_rooms if n.zone_id == zid]
            if not z_nodes:
                continue
            state_lbl = "expanded" if all(n.expanded for n in z_nodes) else ("partial" if any(n.expanded for n in z_nodes) else "collapsed")
            parts: list[str] = []
            for n in sorted(z_nodes, key=lambda x: x.room_id):
                tag_str = f" [{' '.join(sorted(n.tags))}]" if n.tags else ""
                item_str = f" ({len(n.items)} items)" if n.items else ""
                parts.append(f"{n.room_id} ({n.name}){tag_str}{item_str}")
            lines.append(f"- {zid} [{state_lbl}]: {', '.join(parts)}")
        return "\n".join(lines)

    @staticmethod
    def _rel_dist_bearing(
        tx: float, ty: float, robot_pose: tuple[float, float, float] | None
    ) -> tuple[float, int] | None:
        """Compute distance and relative bearing strictly from known map coordinates and estimated robot pose."""
        if robot_pose is None:
            return None
        rx, ry, ryaw = robot_pose
        dist = round(math.hypot(tx - rx, ty - ry), 2)
        rel = math.atan2(ty - ry, tx - rx) - ryaw
        brg = int(round(math.degrees(math.atan2(math.sin(rel), math.cos(rel)))))
        if brg == -180:
            brg = 180
        return dist, brg

    def _format_room_incident(
        self, room_id: str, robot_pose: tuple[float, float, float] | None = None
    ) -> str:
        """Format a single room using Google 'Talk Like a Graph' incident-style encoding."""
        node = self.rooms[room_id]
        tags_str = f", tags={' '.join(sorted(node.tags))}" if node.tags else ""
        center_str = ""
        if node.known:
            rm = self.world.room_map[room_id]
            center_str = f", center=({rm.center_x:g},{rm.center_y:g})"
        lines = [
            f"{node.room_id} ({node.name}) [zone={node.zone_id}{center_str}, visited={'yes' if node.visited else 'no'}{tags_str}] is connected to:"
        ]
        incident_edges = [
            e for e in self.edges.values() if e.known and room_id in (e.room_a, e.room_b)
        ]
        incident_edges.sort(key=lambda e: e.other(room_id))
        if not incident_edges:
            lines.append("  - (no known connections yet)")
        for e in incident_edges:
            nb_id = e.other(room_id)
            nb = self.rooms[nb_id]
            if e.accessibility == "blocked" and e.blocker_id:
                acc_str = f", access=blocked by {e.blocker_id}"
            elif e.accessibility == "closed_door" and e.door_id:
                acc_str = f", access=closed_door ({e.door_id})"
            elif e.accessibility == "open":
                acc_str = f", access=open (door {e.door_id})" if e.door_id else ", access=open"
            else:
                acc_str = f", door={e.door_id}" if e.door_id else ""
            nb_tags = f", tags={' '.join(sorted(nb.tags))}" if nb.tags else ""
            est_b = round(e.est_battery_pct * self.battery_scale, 1)
            lines.append(
                f"  - {nb.room_id} ({nb.name}) [dist={e.distance_m:.1f}m, est_batt={est_b:.1f}%{acc_str}{nb_tags}]"
            )
        if node.items:
            item_txts: list[str] = []
            for it in sorted(node.items.values(), key=lambda x: x.item_id):
                rel = self._rel_dist_bearing(it.x, it.y, robot_pose)
                st_p = f", state={it.state}" if it.state is not None else ""
                rel_p = f", {rel[0]:g}m, {rel[1]:+d}°" if rel is not None else ""
                item_txts.append(f"{it.item_id} ({it.kind}{st_p}, xy=({it.x:g},{it.y:g}){rel_p})")
            lines.append(f"  Discovered items in {node.room_id}: {'; '.join(item_txts)}")
        else:
            lines.append(f"  Discovered items in {node.room_id}: none")
        return "\n".join(lines)

    def _resolve_query_targets(self, targets: list[str]) -> tuple[list[str], list[str]]:
        """Resolve zone names or room IDs/names strictly against KNOWN rooms."""
        if not targets:
            return sorted(rid for rid, n in self.rooms.items() if n.known), []
        resolved: list[str] = []
        unknown: list[str] = []
        seen: set[str] = set()
        for raw in targets:
            t = raw.strip()
            t_low = t.lower()
            matched_zone = next((z for z in ZONE_ORDER if z.lower() == t_low), None)
            if matched_zone is not None:
                z_rids = sorted(rid for rid, n in self.rooms.items() if n.known and n.zone_id == matched_zone)
                if z_rids:
                    for rid in z_rids:
                        if rid not in seen:
                            seen.add(rid)
                            resolved.append(rid)
                else:
                    unknown.append(t)
                continue
            rm = self.world.resolve_room(t)
            if rm is not None and self.rooms[rm.room_id].known:
                if rm.room_id not in seen:
                    seen.add(rm.room_id)
                    resolved.append(rm.room_id)
            else:
                unknown.append(t)
        return resolved, unknown

    def query_map(
        self,
        action: Literal["overview", "expand", "collapse", "find"] = "expand",
        targets: list[str] | None = None,
        item_query: str | None = None,
        robot_pose: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Computationally-free SayPlan scene-graph query using Talk-Like-a-Graph incident encoding."""
        t_list = targets or []
        if action == "overview":
            known_blocks = [
                {"edge": e.label(), "status": e.accessibility, "by": e.blocker_id}
                for e in sorted(self.edges.values(), key=lambda x: x.label())
                if e.known and e.accessibility in ("blocked", "closed_door")
            ]
            return {
                "ok": True,
                "action": "overview",
                "prior_mode": self.prior_mode,
                "known_rooms": sorted(rid for rid, n in self.rooms.items() if n.known),
                "visited_rooms": sorted(rid for rid, n in self.rooms.items() if n.visited),
                "expanded_rooms": sorted(rid for rid, n in self.rooms.items() if n.expanded),
                "known_restrictions": known_blocks,
                "map_text": self.format_collapsed_overview(),
            }

        if action == "collapse":
            rids, unknown = self._resolve_query_targets(t_list)
            for rid in rids:
                self.rooms[rid].expanded = False
            return {
                "ok": True,
                "action": "collapse",
                "collapsed_rooms": rids,
                "unknown_targets": unknown,
                "map_text": self.format_collapsed_overview(),
            }

        if action == "find":
            q = (item_query or (t_list[0] if t_list else "")).strip().lower()
            if not q:
                return {"ok": False, "error": "MISSING_ITEM_QUERY"}
            matches: list[dict[str, Any]] = []
            for node in sorted(self.rooms.values(), key=lambda x: x.room_id):
                if not node.known:
                    continue
                for it in sorted(node.items.values(), key=lambda x: x.item_id):
                    hay = f"{it.item_id} {it.kind} {node.room_id} {node.name} {it.state}".lower()
                    if q in hay:
                        entry = it.to_dict()
                        rel = self._rel_dist_bearing(it.x, it.y, robot_pose)
                        if rel is not None:
                            entry["distance_m"] = rel[0]
                            entry["bearing_deg"] = rel[1]
                        matches.append(entry)
            for e in sorted(self.edges.values(), key=lambda x: x.label()):
                if not e.known:
                    continue
                if e.door_id and q in f"{e.door_id} door {e.label()} {e.accessibility}".lower():
                    matches.append(
                        {
                            "id": e.door_id,
                            "kind": "motorized_door",
                            "edge": e.label(),
                            "status": e.accessibility,
                        }
                    )
            return {"ok": True, "action": "find", "query": q, "matches": matches}

        rids, unknown = self._resolve_query_targets(t_list)
        for rid in rids:
            self.rooms[rid].expanded = True
        blocks = [self._format_room_incident(rid, robot_pose=robot_pose) for rid in rids]
        return {
            "ok": True,
            "action": "expand",
            "expanded_rooms": rids,
            "unknown_targets": unknown,
            "incident_map": "\n\n".join(blocks),
        }
