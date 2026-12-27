"""Order-invariant metadata parsing, clock decoding, and unit helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np


def natural_key(text: Any) -> list[int | str]:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text))]


def find_field(col: Mapping[str, int], exact: str, suffix: str) -> int | None:
    if exact in col:
        return col[exact]
    for name, idx in col.items():
        if name.endswith(suffix):
            return idx
    return None


def decode_clock(
    obs: np.ndarray,
    col: Mapping[str, int],
    day_start: float,
    step_k: int,
) -> tuple[float, int | None]:
    """Decode (hour_of_day in [0, 24), day_of_week in {0..6}) with float32 rounding fix.

    Without round(), float32 Saturday can decode as 4.999999999 and trigger a false
    weekday morning recovery (+1.2 to +1.5% cold-climate loss).
    """
    hour = (day_start + step_k / 12.0) % 24.0
    day: int | None = None
    if "hod_sin_000" in col and "hod_cos_000" in col:
        ang = math.atan2(float(obs[col["hod_sin_000"]]), float(obs[col["hod_cos_000"]]))
        hour = (ang % (2.0 * math.pi)) * 12.0 / math.pi
    if "dow_sin_000" in col and "dow_cos_000" in col:
        ang = math.atan2(float(obs[col["dow_sin_000"]]), float(obs[col["dow_cos_000"]]))
        day = int(round((ang % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7
    return float(hour), day


def hours_to_start(hour: float, day: int | None, day_start: float) -> float:
    """Hours until the next scheduled comfort period (Monday = 0, Sat = 5, Sun = 6)."""
    if day is None:
        return (day_start - hour) % 24.0
    if day <= 4 and hour < day_start:
        return day_start - hour
    tomorrow = (day + 1) % 7
    if tomorrow <= 4:
        return 24.0 - hour + day_start
    return 99.0


def extract_floor_components(
    zone_map: Any,
    zones: list[str],
    fallback_area_m2: float = 120.0,
    cell_area_m2: float = 0.04,
) -> tuple[np.ndarray, np.ndarray | None, list[tuple[int, int]] | None]:
    """Extract room floor areas (m^2), connected-component label map, and perimeter stats.

    Connected interior regions (grid == 0) are numbered in row-major order of first cell,
    matching the starter-kit floor plan generator convention.
    """
    n = len(zones)
    fallback = np.full(n, fallback_area_m2, dtype=float)
    if zone_map is None:
        return fallback, None, None
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size == 0 or grid.size > 6_000_000:
        return fallback, None, None
    # Case 1: explicit integer room-ID labels in zone_map (room_N -> pixel == N)
    room_nums = []
    for i, z in enumerate(zones):
        m = re.search(r"(\d+)$", z)
        room_nums.append(int(m.group(1)) if m else (i + 1))
    uniq = set(np.unique(grid).tolist())
    matched = sum(1 for rn in room_nums if rn > 0 and rn in uniq)
    if matched == n and len(uniq) > 2:
        label = np.zeros(grid.shape, dtype=np.int32)
        areas = fallback.copy()
        room_to_tag: list[tuple[int, int]] = []
        for i, rn in enumerate(room_nums):
            mask = grid == rn
            cnt = int(np.sum(mask))
            if cnt > 0:
                tag = i + 1
                label[mask] = tag
                areas[i] = max(4.0, cell_area_m2 * cnt)
                room_to_tag.append((i, tag))
            else:
                room_to_tag.append((i, -1))
        return areas, label, room_to_tag
    # Case 2: binary floor plan (0 = interior room, non-zero = wall/exterior)
    interior = grid == 0
    rows, cols = grid.shape
    label = np.zeros(grid.shape, dtype=np.int32)
    sizes: list[int] = []
    # 4-connected flood fill using flat indices for speed on large maps
    flat_int = interior.ravel()
    flat_lab = label.ravel()
    for start in np.flatnonzero(flat_int):
        if flat_lab[start]:
            continue
        tag = len(sizes) + 1
        flat_lab[start] = tag
        stack = [int(start)]
        cnt = 0
        while stack:
            idx = stack.pop()
            cnt += 1
            r, c = divmod(idx, cols)
            if r > 0 and flat_int[idx - cols] and not flat_lab[idx - cols]:
                flat_lab[idx - cols] = tag
                stack.append(idx - cols)
            if r + 1 < rows and flat_int[idx + cols] and not flat_lab[idx + cols]:
                flat_lab[idx + cols] = tag
                stack.append(idx + cols)
            if c > 0 and flat_int[idx - 1] and not flat_lab[idx - 1]:
                flat_lab[idx - 1] = tag
                stack.append(idx - 1)
            if c + 1 < cols and flat_int[idx + 1] and not flat_lab[idx + 1]:
                flat_lab[idx + 1] = tag
                stack.append(idx + 1)
        sizes.append(cnt)
    if len(sizes) != n:
        return fallback, None, None
    areas = fallback.copy()
    room_to_tag: list[tuple[int, int]] = []
    for i, z in enumerate(zones):
        m = re.search(r"(\d+)$", z)
        num = int(m.group(1)) - 1 if m else i
        if 0 <= num < len(sizes):
            areas[i] = max(4.0, cell_area_m2 * sizes[num])
            room_to_tag.append((i, num + 1))
        else:
            room_to_tag.append((i, -1))
    return areas, label, room_to_tag


def parse_building_meta(building_meta_data: Mapping[str, Any]) -> dict[str, Any]:
    """Build order-invariant index tables once per building (safe against Kaggle relay key reordering)."""
    meta = building_meta_data
    names = [str(n) for n in meta["observation_field_names"]]
    col = {name: i for i, name in enumerate(names)}
    zone_actions = meta["zone_action_indices"]
    zones = sorted(zone_actions.keys(), key=natural_key)
    nz = len(zones)
    index_of = {z: i for i, z in enumerate(zones)}

    damper_slot = np.array(
        [int(zone_actions[z]["supply_air_damper_percentage_command"]) for z in zones],
        dtype=np.int32,
    )
    valve_slot = np.array(
        [int(zone_actions[z]["reheat_valve_percentage_command"]) for z in zones],
        dtype=np.int32,
    )
    temp_col = np.array([col[f"{z}_zone_air_temperature_sensor"] for z in zones], dtype=np.int32)
    flow_col = np.array(
        [col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in zones],
        dtype=np.int32,
    )

    assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
    ahus = sorted(assignments.keys(), key=natural_key)
    na = len(ahus)
    members: list[np.ndarray] = []
    zone_ahu = np.zeros(nz, dtype=np.int32)
    outside_col: list[int | None] = []
    for a, ahu in enumerate(ahus):
        group_ids = [
            index_of[str(room).replace("room_", "VAV_")]
            for room in sorted(assignments[ahu], key=natural_key)
            if str(room).replace("room_", "VAV_") in index_of
        ]
        grp = np.array(group_ids, dtype=np.int32)
        members.append(grp)
        zone_ahu[grp] = a
        outside_col.append(find_field(col, f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor"))

    # Match positional lists safely
    sat_slot = [int(i) for i in meta["temp_indices"]]
    pressure_slot = [int(i) for i in meta["pressure_indices"]]
    recirc_slot = [int(i) for i in meta["recirculation_indices"]]
    water_slot = [int(i) for i in meta["water_indices"]]

    # Also support exact per-AHU action-index lookup if present in metadata
    ahu_actions = meta.get("ahu_action_indices") or {}
    if isinstance(ahu_actions, Mapping) and all(a in ahu_actions for a in ahus):
        sat_slot = [int(ahu_actions[a].get("supply_air_temperature_setpoint", sat_slot[i])) for i, a in enumerate(ahus)]
        pressure_slot = [int(ahu_actions[a].get("supply_air_static_pressure_setpoint", pressure_slot[i])) for i, a in enumerate(ahus)]
        recirc_slot = [int(ahu_actions[a].get("recirculation_percentage_command", recirc_slot[i])) for i, a in enumerate(ahus)]

    zmap = meta.get("zone_map")
    if zmap is None:
        zmap = meta.get("floor_plan")
    areas, label_map, room_to_tag = extract_floor_components(zmap, zones)
    return {
        "n_continuous": int(meta["n_continuous_action"]),
        "n_discrete": int(meta["n_discrete_action"]),
        "obs_names": names,
        "n_obs": len(names),
        "col": col,
        "obs_norm": meta.get("observation_normalization_metadata", {}) or {},
        "act_norm": meta.get("action_normalization_metadata", {}) or {},
        "zones": zones,
        "nz": nz,
        "damper_slot": damper_slot,
        "valve_slot": valve_slot,
        "temp_col": temp_col,
        "flow_col": flow_col,
        "ahus": ahus,
        "na": na,
        "members": members,
        "zone_ahu": zone_ahu,
        "outside_col": outside_col,
        "sat_slot": sat_slot,
        "pressure_slot": pressure_slot,
        "recirc_slot": recirc_slot,
        "water_slot": water_slot,
        "water_col": find_field(col, "hws_supply_water_temperature_sensor", "supply_water_temperature_sensor"),
        "now_col": col.get("comfort_mode_now"),
        "count_col": col.get("num_occupants"),
        "comfort": tuple(float(v) for v in meta["comfort_temp_window"]),
        "day_start": float(meta.get("morning_start_hour", 6)),
        "day_end": float(meta.get("evening_start_hour", 19)),
        "area": areas,
        "label_map": label_map,
        "room_to_tag": room_to_tag,
    }


def decode_kelvin(obs_norm: Mapping[str, Any], value: float, key: str, default: float) -> float:
    v = float(value)
    if 150.0 < v < 450.0:
        return v
    info = obs_norm.get(key, {})
    mean = float(info.get("sample_mean", default))
    std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
    v = v * std + mean
    return v if np.isfinite(v) and 150.0 < v < 450.0 else default


def encode_action(
    act_norm: Mapping[str, Any],
    key: str,
    value: float | np.ndarray,
    low: float,
    high: float,
    round_up_f32: bool = False,
) -> float | np.ndarray:
    """Normalize native setpoint to action range; optionally round up in float32."""
    info = act_norm.get(key, {})
    lo = float(info.get("min_native_value", low))
    hi = float(info.get("max_native_value", high))
    nlo = float(info.get("min_normalized_value", -1.0))
    nhi = float(info.get("max_normalized_value", 1.0))
    clipped = np.clip(value, lo, hi)
    normed = nlo + (clipped - lo) * (nhi - nlo) / max(hi - lo, 1e-9)
    if not round_up_f32:
        return normed
    arr = np.asarray(normed, dtype=np.float32)
    decoded = lo + (arr.astype(np.float64) - nlo) * (hi - lo) / max(nhi - nlo, 1e-9)
    under = decoded < (np.asarray(clipped, dtype=np.float64) - 1e-9)
    if np.any(under):
        arr = np.where(under, np.nextafter(arr, np.float32(nhi)), arr)
    return float(arr) if np.ndim(value) == 0 else arr
