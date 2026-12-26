"""k01_eda_baseline: Audit live Kaggle simulator revision, metadata schema, building sizes,
weather strips, ASHP vs Boiler prevalence, First-Law energy ledger, and fresh baselines.
Runs on Kaggle CPU only (Internet OFF).
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import inspect
import json
import os
import pathlib
import sys
import time
import yaml

import numpy as np

DATA_DIR = pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
OUT_DIR = pathlib.Path("/kaggle/working")
sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(DATA_DIR / "kaggle_evaluation"))


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_one_baseline(args):
    building, weather, policy_name, steps = args
    sys.path.insert(0, str(DATA_DIR))
    from smart_buildings import evaluate as ev

    env, meta, action_spec = ev.load_scenario(building, weather)
    pol_cls = ev.POLICY_MAP[policy_name]
    pol = pol_cls(meta, action_spec)
    ts = env.reset()
    total_r = 0.0
    total_prod = 0.0
    total_elec_cost = 0.0
    total_gas_cost = 0.0
    total_carbon = 0.0
    for _ in range(steps):
        obs = ts.observation
        action = pol.get_action(obs)
        ts = env.step(action)
        r = float(ts.reward)
        total_r += r
        if hasattr(env, "reward_response") and env.reward_response is not None:
            rr = env.reward_response
            total_prod += float(getattr(rr, "productivity_reward", 0.0))
            total_elec_cost += float(getattr(rr, "electricity_energy_cost", 0.0))
            total_gas_cost += float(getattr(rr, "natural_gas_energy_cost", 0.0))
            total_carbon += float(getattr(rr, "carbon_emitted", 0.0))
    return {
        "building": building,
        "weather": weather,
        "policy": policy_name,
        "steps": steps,
        "total_reward": total_r,
        "loss": -total_r / steps,
        "prod_sum": total_prod,
        "elec_cost_sum": total_elec_cost,
        "gas_cost_sum": total_gas_cost,
        "carbon_sum": total_carbon,
        "n_ahus": len(meta["temp_indices"]),
        "n_zones": len(meta["zone_temp_indices"]),
    }


def main():
    t0 = time.time()
    report = {"data_dir": str(DATA_DIR), "exists": DATA_DIR.exists()}
    if not DATA_DIR.exists():
        alt = list(pathlib.Path("/kaggle/input").glob("*smart*"))
        report["alt_inputs"] = [str(x) for x in alt]
        print(json.dumps(report, indent=2))
        return

    # 1. File hashes and PR #2 / #3 verification
    sb = DATA_DIR / "smart_buildings"
    sim_dir = sb / "smart_control" / "simulator"
    checks = {}
    for rel in [
        "smart_control/simulator/boiler.py",
        "smart_control/simulator/simulator_flexible_floor_plan.py",
        "smart_control/simulator/air_source_heat_pump.py",
        "smart_control/utils/materials.py",
        "smart_control/environment/environment.py",
        "evaluate.py",
        "training_set.yaml",
    ]:
        p = sb / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            checks[rel] = {"sha16": sha256_file(p), "bytes": p.stat().st_size}
            if "boiler.py" in rel:
                checks[rel]["has_energy_balance"] = "energy_balance" in txt
                checks[rel]["has_apply_heat_draw"] = "apply_heat_draw" in txt
            if "simulator_flexible_floor_plan.py" in rel:
                checks[rel]["has_recirculation_temps"] = "_recirculation_temps" in txt
                checks[rel]["has_apply_heat_draw"] = "apply_heat_draw" in txt
                checks[rel]["has_ashp_import"] = "AirSourceHeatPump" in txt or "air_source_heat_pump" in txt
            if "air_source_heat_pump.py" in rel:
                checks[rel]["has_max_capacity_clamp"] = "min(" in txt and "_max_capacity_w" in txt
    report["simulator_checks"] = checks

    # 2. Training set, buildings, weather presets, ASHP vs Boiler
    ts_yaml = yaml.safe_load((sb / "training_set.yaml").read_text()) if (sb / "training_set.yaml").exists() else {}
    report["training_set_keys"] = list(ts_yaml.keys()) if isinstance(ts_yaml, dict) else type(ts_yaml).__name__
    buildings_info = {}
    for bf in sorted((sb / "buildings").glob("*.yaml")):
        bdata = yaml.safe_load(bf.read_text())
        buildings_info[bf.stem] = bdata
    report["buildings_yaml"] = buildings_info

    weathers = sorted(p.stem for p in (sb / "weather").glob("*")) if (sb / "weather").exists() else []
    report["weather_files"] = weathers

    scenarios_dir = sb / "training_scenarios"
    pairs = []
    gin_heating = {"boiler": 0, "ashp": 0, "other": 0}
    if scenarios_dir.exists():
        for bdir in sorted(scenarios_dir.iterdir()):
            if not bdir.is_dir():
                continue
            for wdir in sorted(bdir.iterdir()):
                if not wdir.is_dir():
                    continue
                pairs.append((bdir.name, wdir.name))
                cfg = wdir / "config.gin"
                if cfg.exists():
                    t = cfg.read_text(encoding="utf-8", errors="ignore")
                    if "AirSourceHeatPump" in t:
                        gin_heating["ashp"] += 1
                    elif "Boiler" in t:
                        gin_heating["boiler"] += 1
                    else:
                        gin_heating["other"] += 1
    report["n_training_scenarios"] = len(pairs)
    report["training_pairs"] = pairs
    report["gin_heating_counts"] = gin_heating

    # 3. Inspect exact building_meta_data schema + zone area stats on all 6 buildings
    from smart_buildings import evaluate as ev
    report["policy_map_keys"] = list(ev.POLICY_MAP.keys())
    report["eval_funcs"] = [k for k in dir(ev) if not k.startswith("_") and callable(getattr(ev, k))]
    report["load_scenario_sig"] = str(inspect.signature(ev.load_scenario)) if hasattr(ev, "load_scenario") else "MISSING"
    if not hasattr(ev, "load_scenario"):
        out_file = OUT_DIR / "k01_eda_report.json"
        out_file.write_text(json.dumps(report, indent=2, default=str))
        print("evaluate.py missing load_scenario; funcs:", report["eval_funcs"], flush=True)
        return

    seen_b = {}
    sample_meta_summary = None
    for b, w in pairs:
        if b in seen_b:
            continue
        env, meta, spec = ev.load_scenario(b, w)
        zm = meta.get("zone_map")
        areas = []
        if zm is not None:
            arr = np.asarray(zm)
            vals, cnts = np.unique(arr, return_counts=True)
            areas = {int(v): int(c) for v, c in zip(vals, cnts) if v > 0}
        cell_area = float(meta.get("zone_map_resolution", meta.get("grid_spacing", 0.0)) or 0.0)
        seen_b[b] = {
            "weather_sample": w,
            "n_ahus": len(meta["temp_indices"]),
            "n_zones": len(meta["zone_temp_indices"]),
            "n_obs": len(meta["observation_field_names"]),
            "n_cont": int(meta["n_continuous_action"]),
            "n_disc": int(meta["n_discrete_action"]),
            "zone_map_shape": list(np.asarray(zm).shape) if zm is not None else None,
            "n_unique_zone_ids": len(areas),
            "min_zone_cells": min(areas.values()) if areas else None,
            "median_zone_cells": float(np.median(list(areas.values()))) if areas else None,
            "max_zone_cells": max(areas.values()) if areas else None,
            "total_zone_cells": sum(areas.values()) if areas else None,
            "cells_per_ahu": round(sum(areas.values()) / max(1, len(meta["temp_indices"])), 1) if areas else None,
            "extra_meta_scalars": {
                k: (v if isinstance(v, (int, float, str, bool)) else f"<{type(v).__name__}:{len(v) if hasattr(v,'__len__') else ''}>")
                for k, v in meta.items()
            },
        }
        if sample_meta_summary is None:
            sample_meta_summary = {
                "meta_keys": sorted(meta.keys()),
                "action_spec_cont": [list(spec["continuous_action"].shape), float(np.min(spec["continuous_action"].low)), float(np.max(spec["continuous_action"].high))],
                "action_spec_disc": [list(spec["discrete_action"].shape), int(np.min(spec["discrete_action"].low)), int(np.max(spec["discrete_action"].high))],
                "obs_names_sample": list(meta["observation_field_names"][:25]) + ["..."] + list(meta["observation_field_names"][-20:]),
                "zone_action_sample": dict(list(meta["zone_action_indices"].items())[:2]),
                "ahu_zone_assignments": meta["ahu_zone_assignments"],
                "water_indices": meta["water_indices"],
                "temp_indices": meta["temp_indices"],
                "pressure_indices": meta["pressure_indices"],
                "recirculation_indices": meta["recirculation_indices"],
            }
            # Inspect normalization constants & schedule
            for k in ["norm_constants", "observation_normalization", "schedule", "comfort_schedule", "morning_start_hour", "evening_stop_hour", "device_action_bounds"]:
                if k in meta:
                    v = meta[k]
                    sample_meta_summary[k] = v if len(str(v)) < 1500 else str(v)[:1500]
            # Check raw action_bounds / obs field patterns
            norm_keys = [k for k in meta.keys() if any(t in k.lower() for t in ["norm", "bound", "sched", "min", "max", "heat", "cool", "boiler", "water", "pump", "floor", "grid", "res", "spac", "mat", "temp"])]
            sample_meta_summary["relevant_meta_keys"] = sorted(norm_keys)
    report["buildings_stats"] = seen_b
    report["sample_meta"] = sample_meta_summary

    # 4. Run full 8640-step pid_water on 5 representative scenarios (1 per station) for fresh PR #2/#3 baseline anchor
    # First check evaluate.py helpers & runtime of 1 scenario
    print("Checks done in", round(time.time() - t0, 1), "s", flush=True)
    rep_pairs = []
    seen_st = set()
    for b, w in pairs:
        st = w.split("_")[0]
        if st not in seen_st:
            rep_pairs.append((b, w))
            seen_st.add(st)

    # Probe 1 full 8640-step run to measure speed before fanning out all 30
    tp = time.time()
    p0 = run_one_baseline((rep_pairs[0][0], rep_pairs[0][1], "pid_water", 8640))
    sec_per_ep = time.time() - tp
    report["pid_water_timing_sec"] = round(sec_per_ep, 2)
    print(f"1x pid_water 8640 steps: {sec_per_ep:.1f}s -> loss={p0['loss']:.6f}", flush=True)

    # Run all 30 pid_water scenarios in parallel (4 workers)
    ncpu = os.cpu_count() or 2
    report["cpu_count"] = ncpu
    workers = min(4, ncpu)
    print(f"Running all {len(pairs)} pid_water scenarios on {workers} workers...", flush=True)
    jobs = [(b, w, "pid_water", 8640) for b, w in pairs if not (b == rep_pairs[0][0] and w == rep_pairs[0][1])]
    results = [p0]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one_baseline, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  done {res['building']}/{res['weather']}: loss={res['loss']:.5f}", flush=True)
    results.sort(key=lambda r: (r["building"], r["weather"]))
    report["pid_water_30"] = results
    report["pid_water_30_mean_loss"] = float(np.mean([r["loss"] for r in results]))

    # Compare vs stale shipped baseline_returns.json
    br_path = DATA_DIR / "baseline_returns.json"
    if not br_path.exists():
        br_path = sb.parent / "baseline_returns.json"
    if br_path.exists():
        br = json.loads(br_path.read_text())
        stale_pw = [-(br[f"{r['building']}/{r['weather']}"]["pid_water"]) / 8640.0 for r in results if f"{r['building']}/{r['weather']}" in br]
        report["stale_pid_water_30_mean_loss"] = float(np.mean(stale_pw)) if stale_pw else None

    out_file = OUT_DIR / "k01_eda_report.json"
    out_file.write_text(json.dumps(report, indent=2, default=str))
    print(f"SUMMARY: pid_water_30 live mean loss = {report['pid_water_30_mean_loss']:.6f} (stale shipped = {report.get('stale_pid_water_30_mean_loss')})", flush=True)
    print(f"Total runtime: {time.time() - t0:.1f}s -> saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
