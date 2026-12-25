#!/usr/bin/env python3
"""Dual-LLM Commander harness for the GNDM combined-arms wargame.

Each side (Blue and Red) can run a different LLM provider/model:
  - OpenAI / OpenAI-compatible (GPT, vLLM, Groq, OpenRouter)
  - Anthropic (Claude)
  - Google Gemini
  - Local Ollama (e.g. qwen2.5:7b, llama3.1:8b on RTX 5070)
  - Offline structured-reasoning personas (`aggressive_flank`, `combined_arms_defense`)
    for zero-key deterministic runs and CI testing.

Strict fog-of-war: the commander receives ONLY its own team's friendly status and
enemy tracks fused into its Common Operating Picture (COP) from tank LRF/sights,
drone EO/IR sensors, and humanoid squad visual/LiDAR contacts.

API keys are read strictly from environment variables and never printed or logged.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import urllib.request
from typing import Any

import numpy as np

from sim.wargame.engine import ForceOrder, TeamDoctrine, UnitKind, WargameEngine


SYSTEM_PROMPT = """You are a combined-arms tactical commander (humanoid infantry squads, unmanned MBTs, ISR drones).
You receive a JSON SITREP built strictly from your team's sensors (drone EO/IR, tank LRF/sights, infantry contacts).
Return ONLY valid JSON matching this schema:
{
  "rationale": "<1-2 concise sentences explaining your tactical decision>",
  "orders": [
    {"group": "drone_0" | "mbt_platoon_0" | "squad_0" | ..., "target_xy": [x, y], "stance": "advance"|"hold"|"flank"|"orbit"}
  ]
}
Prioritize: (1) keeping ISR drones over unmapped/contested objectives, (2) pairing UMBTs with infantry on key objectives,
(3) flanking detected enemy concentrations while preserving force strength.
CRITICAL WATER RULE: Unitree G1 humanoid robots are NOT waterproof and CANNOT enter river water! Always route ground
infantry squads and UMBTs across the listed bridge crossings (never straight across the river). Only ISR drones may fly over water."""


@dataclass
class DecisionRecord:
    t: float
    team: str
    model_label: str
    rationale: str
    n_orders: int
    cop_contacts: int
    used_fallback: bool = False


def build_sensor_sitrep(engine: WargameEngine, team_id: int, max_track_age_s: float = 25.0) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build a fog-of-war sensor SITREP for `team_id` + mapping from group_id -> unit_indices."""
    t_name = "blue" if team_id == 0 else "red"
    mine = (engine.team == team_id) & engine.alive
    enemy = (engine.team != team_id) & engine.alive

    groups: dict[str, np.ndarray] = {}
    friendly_summary: dict[str, Any] = {"drones": [], "mbt_platoons": [], "infantry_squads": []}

    # Drones
    drones = np.flatnonzero(mine & (engine.kind == UnitKind.DRONE))
    for k, uid in enumerate(drones):
        gid = f"drone_{k}"
        groups[gid] = np.array([uid], dtype=np.int32)
        friendly_summary["drones"].append({
            "group": gid,
            "xy": [round(float(engine.pos[uid, 0]), 1), round(float(engine.pos[uid, 1]), 1)],
            "battery_pct": round(100.0 * float(engine.battery[uid]), 0),
        })

    # UMBT platoons (2 tanks per platoon)
    mbts = np.flatnonzero(mine & (engine.kind == UnitKind.MBT))
    for k in range(0, mbts.size, 2):
        grp = mbts[k : k + 2]
        gid = f"mbt_platoon_{k // 2}"
        groups[gid] = grp
        c = np.mean(engine.pos[grp, :2], axis=0)
        friendly_summary["mbt_platoons"].append({
            "group": gid,
            "count": int(grp.size),
            "xy": [round(float(c[0]), 1), round(float(c[1]), 1)],
            "avg_hp_pct": round(100.0 * float(np.mean(engine.hp[grp])) / 1200.0, 0),
        })

    # Humanoid infantry squads
    infs = np.flatnonzero(mine & (engine.kind == UnitKind.INFANTRY))
    sq = engine.cfg.squad_size
    for k in range(0, infs.size, sq):
        grp = infs[k : k + sq]
        gid = f"squad_{k // sq}"
        groups[gid] = grp
        c = np.mean(engine.pos[grp, :2], axis=0)
        friendly_summary["infantry_squads"].append({
            "group": gid,
            "count": int(grp.size),
            "xy": [round(float(c[0]), 1), round(float(c[1]), 1)],
        })

    # Strict fog-of-war COP contacts (only enemies sensed within max_track_age_s)
    age = engine.t - engine.cop_last_seen[team_id]
    seen_ids = np.flatnonzero(enemy & (age <= max_track_age_s))
    kind_names = {0: "infantry", 1: "mbt", 2: "drone"}
    # Cluster nearby enemy contacts into tactical blobs so the prompt stays compact
    contacts = []
    if seen_ids.size > 0:
        for k_val in (UnitKind.MBT, UnitKind.DRONE, UnitKind.INFANTRY):
            sub = seen_ids[engine.kind[seen_ids] == k_val]
            if sub.size == 0:
                continue
            pts = engine.cop_pos[team_id, sub, :2]
            # Coarse 120 m spatial bucketing
            buckets: dict[tuple[int, int], list[int]] = {}
            for idx_local, u_id in enumerate(sub.tolist()):
                key = (int(math.floor(pts[idx_local, 0] / 120.0)), int(math.floor(pts[idx_local, 1] / 120.0)))
                buckets.setdefault(key, []).append(u_id)
            for u_list in buckets.values():
                u_arr = np.array(u_list, dtype=np.int32)
                c = np.mean(engine.cop_pos[team_id, u_arr, :2], axis=0)
                contacts.append({
                    "kind": kind_names[int(k_val)],
                    "est_count": int(u_arr.size),
                    "xy": [round(float(c[0]), 1), round(float(c[1]), 1)],
                    "age_s": round(float(np.min(age[u_arr])), 1),
                })

    # Objectives
    owner_names = {-1: "neutral", 0: "blue", 1: "red"}
    objs = [
        {
            "id": f"obj_{i}",
            "xy": [round(float(engine.obj_xy[i, 0]), 1), round(float(engine.obj_xy[i, 1]), 1)],
            "owner": owner_names[int(engine.obj_owner[i])],
        }
        for i in range(engine.obj_xy.shape[0])
    ]

    bridges = [
        {"id": f"bridge_{i}", "xy": [round(float(engine.bridge_xy[i, 0]), 1), round(float(engine.bridge_xy[i, 1]), 1)]}
        for i in range(engine.bridge_xy.shape[0])
    ]

    sitrep = {
        "t_s": round(engine.t, 1),
        "team": t_name,
        "friendly": friendly_summary,
        "sensor_cop_contacts": contacts[:16],
        "objectives": objs,
        "bridges": bridges,
        "water_rule": "Ground robots (G1 infantry) and UMBTs cannot enter water; route cross-river moves via bridges.",
    }
    return sitrep, groups


class LLMCommander(TeamDoctrine):
    """Sensor-driven LLM commander supporting distinct models per side."""

    def __init__(
        self,
        team_id: int,
        *,
        provider: str = "offline_aggressive",
        model: str = "tactical-llm-alpha",
        base_url: str | None = None,
        api_key_env: str | None = None,
        timeout_s: float = 12.0,
    ) -> None:
        super().__init__(team_id)
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.timeout_s = float(timeout_s)
        self.history: list[DecisionRecord] = []

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def _call_remote_llm(self, sitrep: dict[str, Any]) -> dict[str, Any] | None:
        user_msg = json.dumps(sitrep, separators=(",", ":"))
        try:
            if self.provider == "ollama":
                url = (self.base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
                payload = {
                    "model": self.model,
                    "stream": False,
                    "format": "json",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                }
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return json.loads(data["message"]["content"])

            if self.provider == "openai":
                key = os.environ.get(self.api_key_env or "OPENAI_API_KEY", "")
                if not key:
                    return None
                url = (self.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
                payload = {
                    "model": self.model,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return json.loads(data["choices"][0]["message"]["content"])

            if self.provider == "anthropic":
                key = os.environ.get(self.api_key_env or "ANTHROPIC_API_KEY", "")
                if not key:
                    return None
                url = (self.base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"
                payload = {
                    "model": self.model,
                    "max_tokens": 700,
                    "system": SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_msg}],
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": key,
                        "anthropic-version": "2023-06-01",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = data["content"][0]["text"]
                s0, s1 = txt.find("{"), txt.rfind("}")
                return json.loads(txt[s0 : s1 + 1]) if (s0 >= 0 and s1 > s0) else None

            if self.provider == "gemini":
                key = os.environ.get(self.api_key_env or "GEMINI_API_KEY", "")
                if not key:
                    return None
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={key}"
                payload = {
                    "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\nSITREP:\n" + user_msg}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
                }
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt)
        except Exception:
            return None
        return None

    def _offline_sensor_plan(self, sitrep: dict[str, Any]) -> dict[str, Any]:
        """Sensor-only tactical planner mimicking two distinct LLM commander styles."""
        aggressive = "aggressive" in self.provider or self.team_id == 0
        objs = sitrep["objectives"]
        contacts = sitrep["sensor_cop_contacts"]
        friendly = sitrep["friendly"]
        t_name = sitrep["team"]

        # Unowned objectives first
        unowned = [o for o in objs if o["owner"] != t_name]
        pool = unowned if unowned else objs
        if not pool:
            return {"rationale": "No objectives on map; holding formation.", "orders": []}

        # Compute team centroid from friendly squads/tanks
        pts = [s["xy"] for s in friendly["infantry_squads"]] + [m["xy"] for m in friendly["mbt_platoons"]]
        cx, cy = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))) if pts else (0.0, 0.0)
        pool_sorted = sorted(pool, key=lambda o: math.hypot(o["xy"][0] - cx, o["xy"][1] - cy))

        # High-value sensor contacts (enemy UMBTs first, then infantry clusters)
        mbt_contacts = [c for c in contacts if c["kind"] == "mbt"]
        inf_contacts = [c for c in contacts if c["kind"] == "infantry"]

        orders = []
        # 1. Drones: scout unowned objectives or shadow detected enemy armor
        for k, dr in enumerate(friendly["drones"]):
            if mbt_contacts and k == 0:
                tgt = mbt_contacts[0]["xy"]
            else:
                tgt = pool_sorted[k % len(pool_sorted)]["xy"]
            orders.append({"group": dr["group"], "target_xy": tgt, "stance": "orbit"})

        # 2. UMBT platoons: aggressive spearheads nearest contested objective / enemy armor;
        #    defensive anchors central objectives & counters detected enemy tanks
        for k, pl in enumerate(friendly["mbt_platoons"]):
            if mbt_contacts and (k == 0 or not aggressive):
                tgt = mbt_contacts[k % len(mbt_contacts)]["xy"]
                stance = "advance" if aggressive else "hold"
            else:
                idx = (k if aggressive else (len(pool_sorted) - 1 - k)) % len(pool_sorted)
                tgt = pool_sorted[idx]["xy"]
                stance = "advance"
            orders.append({"group": pl["group"], "target_xy": tgt, "stance": stance})

        # 3. Humanoid squads: aggressive flanks wide (+y/-y offset) on detected infantry/objectives;
        #    defensive concentrates on the 2-3 closest objectives
        for k, sq in enumerate(friendly["infantry_squads"]):
            if aggressive and inf_contacts and k % 3 == 0:
                base = inf_contacts[k % len(inf_contacts)]["xy"]
                flank_y = 85.0 if (k % 2 == 0) else -85.0
                tgt = [base[0], base[1] + flank_y]
                stance = "flank"
            else:
                span = min(len(pool_sorted), 4 if aggressive else 3)
                tgt = pool_sorted[k % span]["xy"]
                stance = "advance"
            orders.append({"group": sq["group"], "target_xy": tgt, "stance": stance})

        if contacts:
            n_mbt_c = sum(c["est_count"] for c in mbt_contacts)
            n_inf_c = sum(c["est_count"] for c in inf_contacts)
            if aggressive:
                rat = (f"COP reports {n_mbt_c} enemy MBT, {n_inf_c} inf. Tasking drones to track armor, "
                       f"spearheading UMBTs on {pool_sorted[0]['id']} with flanking G1 squads.")
            else:
                rat = (f"Sensors detect {n_mbt_c} MBT & {n_inf_c} inf. Anchoring UMBTs in anti-armor "
                       f"overwatch and consolidating G1 squads on top {min(3, len(pool_sorted))} objectives.")
        else:
            if aggressive:
                rat = f"No enemy contacts on COP yet. Pushing ISR drones deep and bounding G1+UMBT onto {pool_sorted[0]['id']}."
            else:
                rat = f"COP clear; deploying drone screen forward while securing nearest objectives ({pool_sorted[0]['id']})."
        return {"rationale": rat, "orders": orders}

    def decide(self, engine: WargameEngine) -> list[ForceOrder]:
        sitrep, groups = build_sensor_sitrep(engine, self.team_id)
        used_fallback = False
        plan = None
        if self.provider in ("openai", "anthropic", "gemini", "ollama"):
            plan = self._call_remote_llm(sitrep)
        if plan is None:
            used_fallback = self.provider in ("openai", "anthropic", "gemini", "ollama")
            plan = self._offline_sensor_plan(sitrep)

        rationale = str(plan.get("rationale", "Executing combined-arms maneuver."))
        out_orders: list[ForceOrder] = []
        for item in plan.get("orders", []):
            gid = str(item.get("group", ""))
            if gid not in groups:
                continue
            xy = item.get("target_xy")
            if not isinstance(xy, (list, tuple)) or len(xy) != 2:
                continue
            tx, ty = float(xy[0]), float(xy[1])
            # Bridge-aware river crossing: robots cannot enter water, so route cross-river ground orders via nearest bridge!
            u_idx = groups[gid]
            if (
                not gid.startswith("drone")
                and getattr(engine, "has_river", False)
                and getattr(engine, "_river_xr", None) is not None
                and engine.bridge_xy.shape[0] > 0
                and u_idx.size > 0
            ):
                cx = float(np.mean(engine.pos[u_idx, 0]))
                cy = float(np.mean(engine.pos[u_idx, 1]))
                rx_c = float(engine._river_xr(np.array([cy], dtype=np.float32))[0])
                rx_t = float(engine._river_xr(np.array([ty], dtype=np.float32))[0])
                if (cx - rx_c) * (tx - rx_t) < 0.0:
                    # Target is on the far bank: route through the nearest bridge crossing first!
                    d_br = np.hypot(engine.bridge_xy[:, 0] - cx, engine.bridge_xy[:, 1] - cy) + 0.5 * np.hypot(engine.bridge_xy[:, 0] - tx, engine.bridge_xy[:, 1] - ty)
                    bi = int(np.argmin(d_br))
                    bx, by = float(engine.bridge_xy[bi, 0]), float(engine.bridge_xy[bi, 1])
                    # If not yet on the bridge approach, aim for bridge center; once near bridge, aim 22 m onto far bank
                    if math.hypot(cx - bx, cy - by) > 22.0:
                        tx, ty = bx, by
                    else:
                        far_sign = 1.0 if (tx > rx_t) else -1.0
                        tx, ty = bx + far_sign * 24.0, by
            stance = str(item.get("stance", "advance"))
            out_orders.append(
                ForceOrder(
                    unit_indices=u_idx,
                    target_xy=(tx, ty),
                    stance=stance,
                    altitude_agl=80.0,
                )
            )

        self.history.append(
            DecisionRecord(
                t=round(engine.t, 1),
                team="blue" if self.team_id == 0 else "red",
                model_label=self.label,
                rationale=rationale,
                n_orders=len(out_orders),
                cop_contacts=len(sitrep["sensor_cop_contacts"]),
                used_fallback=used_fallback,
            )
        )
        return out_orders
