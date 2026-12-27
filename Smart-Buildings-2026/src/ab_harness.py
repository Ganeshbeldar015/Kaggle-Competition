"""Reusable Kaggle CPU paired A/B evaluator & disjoint rescaled OOD panel generator.

Bundled into Kaggle kernels by src/build_kernel.py (never run locally).
Uses exact shipped building_train_*.yaml ranges (verified in k01_eda_report.json)
so generated OOD buildings match the competition scale instead of the 2.3x oversized
default run_floor_generator.py ranges.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Any

import numpy as np

# Verified from k01_eda_report.json across all 6 shipped building_train_*.yaml files
COMP_RANGES = dict(
    width=(315, 435),
    height=(185, 305),
    num_floors=(2, 4),
    min_room_size=(25, 36),
    room_size_span=(11, 16),
    shape_ratio=(0.29, 0.39),
    composite_coverage=(0.65, 0.81),
    composite_style="architectural",
    num_ahus=(3, 7),
    occupants_per_zone=(1, 2),
)

# Strictly unused weather strips already shipped in the competition dataset:
# Used in train: atlanta{1,2,3,5,6,8}, denver{2,3,5,6,7,8}, fairbanks{1,2,4,5,7,8},
#                phoenix{1,3,4,5,6,8}, singapore{1,3,4,6,7,8}, minneapolis{none}
HELD_OUT_TUNE_WEATHERS = [
    "atlanta_4", "denver_1", "fairbanks_3", "phoenix_2", "singapore_2",
    "minneapolis_1", "minneapolis_2",
]
HELD_OUT_CONFIRM_WEATHERS = [
    "atlanta_7", "denver_4", "fairbanks_6", "phoenix_7", "singapore_5",
    "minneapolis_5", "minneapolis_6",
]


def _pick_coldest_unused_weathers(sb: pathlib.Path, count: int = 2) -> list[str]:
    """Select the coldest unused shipped weather strips by YAML temperature summary (no calendar lookup)."""
    unused = [
        "atlanta_4", "atlanta_7", "denver_1", "denver_4", "fairbanks_3", "fairbanks_6",
        "phoenix_2", "phoenix_7", "singapore_2", "singapore_5",
        "minneapolis_1", "minneapolis_2", "minneapolis_3", "minneapolis_4",
        "minneapolis_5", "minneapolis_6", "minneapolis_7", "minneapolis_8",
    ]
    import yaml
    scored: list[tuple[float, str]] = []
    for w in unused:
        wp = sb / "weather" / f"{w}.yaml"
        if not wp.exists():
            continue
        data = yaml.safe_load(wp.read_text(encoding="utf-8"))
        # Average any temperature readings present, else fall back to filename
        vals: list[float] = []
        txt = wp.read_text(encoding="utf-8")
        if isinstance(data, dict):
            for k in ("mean_temp_k", "mean_temp_c", "avg_temp", "low_temp", "min_temp_k", "min_temp_c", "temperature_mean"):
                if isinstance(data.get(k), (int, float)):
                    vals.append(float(data[k]))
            if not vals and isinstance(data.get("weather_file"), str):
                csv_p = sb / "weather" / data["weather_file"]
                if not csv_p.exists():
                    csv_p = sb / "weather" / "csv" / pathlib.Path(data["weather_file"]).name
                if csv_p.exists():
                    import pandas as _pd
                    df = _pd.read_csv(csv_p)
                    for col in df.columns:
                        if "temp" in col.lower() or "dry" in col.lower():
                            vals.append(float(df[col].mean()))
                            break
        if not vals:
            # Parse explicit numeric temp hints inside YAML text if structured differently
            import re as _re
            ms = [float(x) for x in _re.findall(r"temp[^0-9\-]*(-?\d+(?:\.\d+)?)", txt, _re.I)]
            vals = ms[:5]
        mean_t = float(np.mean(vals)) if vals else 999.0
        scored.append((mean_t, w))
    scored.sort()
    print(f"  weather cold ranking (top 6): {[(w, round(t, 2)) for t, w in scored[:6]]}", flush=True)
    return [w for _, w in scored[:count]]


def _generate_rescaled_buildings(
    data_dir: pathlib.Path,
    out_dir: pathlib.Path,
    seed_start: int,
    count: int,
    prefix: str,
    occ_override: int | None = None,
) -> list[pathlib.Path]:
    """Generate `count` valid rescaled building YAMLs with Latin-hypercube materials."""
    os.chdir(data_dir)
    sys.path.insert(0, str(data_dir))
    from smart_buildings.smart_control.utils.config_generator import generate_config
    from smart_buildings.smart_control.utils.materials import draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )
    import yaml

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_weather = data_dir / "smart_buildings" / "weather" / "atlanta_4.yaml"
    probe_root = out_dir / "_probe"
    mats = draw_materials(random.Random(seed_start), count)
    valid_paths: list[pathlib.Path] = []
    seed = seed_start
    attempts = 0
    while len(valid_paths) < count and attempts < count * 5:
        attempts += 1
        name = f"{prefix}_{seed}"
        cfg = generate_config(name=name, seed=seed, building_shape="composite", **COMP_RANGES)
        if occ_override is not None:
            cfg["simulation"]["occupants_per_zone"] = int(occ_override)
        cfg["materials"] = mats[len(valid_paths)]
        p = out_dir / f"{name}.yaml"
        p.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")
        # Validate floor plan has no < 20 m^2 sliver zone (PR #5) AND builds cleanly in FiniteDifferenceSolver
        try:
            import gin as _gin
            from smart_buildings import evaluate as _ev
            scfg = load_scenario_from_parts(str(p), str(probe_weather), output_base_dir=str(probe_root))
            res = generate_scenario_from_config(scfg)
            _gin.clear_config()
            _ev.load_hybrid_environment(str(pathlib.Path(res["output_dir"]) / "config.gin"))
        except Exception:
            p.unlink(missing_ok=True)
            seed += 1
            continue
        valid_paths.append(p)
        seed += 1
    if len(valid_paths) < count:
        raise RuntimeError(f"Only generated {len(valid_paths)}/{count} valid rescaled buildings")
    return valid_paths


def build_panel_configs(
    data_dir: pathlib.Path,
    work_dir: pathlib.Path,
    panel_name: str,
) -> list[tuple[str, str, str]]:
    """Return list of (building_name, weather_name, config_dir_path) for requested panel."""
    sb = data_dir / "smart_buildings"
    os.chdir(data_dir)
    sys.path.insert(0, str(data_dir))
    from smart_buildings import evaluate as ev

    if panel_name == "public30":
        cfgs = sorted(ev.discover_config_dirs(sb / "training_scenarios"))
        return [(c.parent.name, c.name, str(c)) for c in cfgs]

    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )

    if panel_name == "ood_tune":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_tune", 1100, 7, "ood_t")
        weathers = HELD_OUT_TUNE_WEATHERS
    elif panel_name == "ood_confirm":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_conf", 2200, 7, "ood_c")
        weathers = HELD_OUT_CONFIRM_WEATHERS
    elif panel_name == "harsh_cold":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_cold", 3300, 4, "ood_h")
        weathers = ["fairbanks_3", "fairbanks_6", "minneapolis_3", "minneapolis_7"]
    elif panel_name == "confirm_6":
        b_paths = _generate_rescaled_buildings(data_dir, work_dir / "b_c6", 4400, 6, "ood_c6")
        weathers = ["fairbanks_6", "minneapolis_5", "denver_4", "atlanta_7", "phoenix_7", "singapore_5"]
    elif panel_name == "confirm_4_k08":
        all_b = _generate_rescaled_buildings(data_dir, work_dir / "b_c6", 4400, 6, "ood_c6")
        b_paths = [all_b[0], all_b[2], all_b[4], all_b[5]]  # 4400, 4407, 4410, 4412
        weathers = ["fairbanks_6", "denver_4", "phoenix_7", "singapore_5"]
    elif panel_name == "cap2_winter_4":
        cold2 = _pick_coldest_unused_weathers(sb, count=2)
        b_c2 = _generate_rescaled_buildings(data_dir, work_dir / "b_cap2", 5500, 2, "ood_w2", occ_override=2)
        b_c1 = _generate_rescaled_buildings(data_dir, work_dir / "b_cap1", 5600, 2, "ood_w1", occ_override=1)
        b_paths = [b_c2[0], b_c1[0], b_c2[1], b_c1[1]]
        weathers = [cold2[0], cold2[1], "denver_4", "phoenix_7"]
    elif panel_name == "true_winter_4":
        # k01e-verified coldest strictly unused weather strips (-18.3 to -24.4 C mins)
        b_c2 = _generate_rescaled_buildings(data_dir, work_dir / "b_tw2", 6500, 2, "ood_tw2", occ_override=2)
        b_c1 = _generate_rescaled_buildings(data_dir, work_dir / "b_tw1", 6600, 2, "ood_tw1", occ_override=1)
        b_paths = [b_c2[0], b_c2[1], b_c1[0], b_c1[1]]
        weathers = ["minneapolis_1", "fairbanks_3", "minneapolis_2", "denver_1"]
    elif panel_name == "cmaes_tune_4":
        # Strictly disjoint OOD-Tune panel for Step 6 Family D (cold shoulder, spring, hot humid, tropical)
        b_c2 = _generate_rescaled_buildings(data_dir, work_dir / "b_ct2", 7100, 2, "ood_ct2", occ_override=2)
        b_c1 = _generate_rescaled_buildings(data_dir, work_dir / "b_ct1", 7200, 2, "ood_ct1", occ_override=1)
        b_paths = [b_c2[0], b_c1[0], b_c2[1], b_c1[1]]
        weathers = ["minneapolis_8", "minneapolis_3", "atlanta_4", "singapore_2"]
    else:
        raise ValueError(f"Unknown panel: {panel_name}")

    scen_root = work_dir / f"scen_{panel_name}"
    out: list[tuple[str, str, str]] = []
    if panel_name == "harsh_cold":
        pairs = [(bp, w) for bp in b_paths for w in weathers]
    elif panel_name in ("confirm_6", "confirm_4_k08", "cap2_winter_4", "true_winter_4", "cmaes_tune_4"):
        pairs = list(zip(b_paths, weathers))
    else:
        pairs = []
        for i, bp in enumerate(b_paths):
            pairs.append((bp, weathers[i % len(weathers)]))
            pairs.append((bp, weathers[(i + 3) % len(weathers)]))

    for bp, wname in pairs:
        wpath = sb / "weather" / f"{wname}.yaml"
        cfg = load_scenario_from_parts(str(bp), str(wpath), output_base_dir=str(scen_root))
        res = generate_scenario_from_config(cfg)
        out_dir = res["output_dir"]
        out.append((bp.stem, wname, str(out_dir)))
    return out


def _eval_one_worker(args: tuple) -> dict[str, Any]:
    data_dir_str, building, weather, cfg_dir_str, policy_name, policy_factory_code, steps, shuffle_meta, obs_noise_k = args
    import gin
    data_dir = pathlib.Path(data_dir_str)
    os.chdir(data_dir)
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    gin.clear_config()
    from smart_buildings import evaluate as ev

    cfg_dir = pathlib.Path(cfg_dir_str)
    try:
        env = ev.load_hybrid_environment(str(cfg_dir / "config.gin"))
        # Match kaggle_evaluation/gateway.py:328 so real floor_plan.npy & zone_map.npy load!
        meta = ev.create_building_meta_data(env, cfg_dir)
        if meta.get("zone_map") is None and meta.get("floor_plan") is None:
            raise RuntimeError(f"Missing zone_map/floor_plan in metadata for {cfg_dir}")
        spec = env.action_spec()
    except Exception as exc:
        return {
            "building": building, "weather": weather, "station": weather.split("_")[0],
            "policy": policy_name, "steps": 0, "loss": float("nan"),
            "comfort_loss": 0.0, "energy_loss": 0.0, "carbon_loss": 0.0,
            "guarded_steps": 0, "elapsed_sec": 0.0, "error": repr(exc), "stats": {},
        }

    if shuffle_meta:
        rng_m = random.Random(12345)
        for key in ("zone_action_indices", "ahu_zone_assignments"):
            if key in meta and isinstance(meta[key], dict):
                items = list(meta[key].items())
                rng_m.shuffle(items)
                meta[key] = dict(items)

    # Resolve policy constructor from global scope inside bundled script
    primary = eval(policy_factory_code, globals(), {"building_meta_data": meta, "action_spec": spec})  # noqa: S307
    pol = GuardedPolicy(
        primary=primary,
        n_continuous=int(meta["n_continuous_action"]),
        n_discrete=int(meta["n_discrete_action"]),
        valve_slots=primary.valve_slot,
        action_spec=spec,
    )

    rst = env.reset()
    obs = rst[0] if isinstance(rst, tuple) else (rst.observation if hasattr(rst, "observation") else rst)
    total_r = 0.0
    p_term = e_term = c_term = 0.0
    rng_n = np.random.default_rng(77) if obs_noise_k > 0.0 else None
    temp_cols = np.asarray(primary.temp_col, dtype=np.int32) if hasattr(primary, "temp_col") else None
    t0 = time.time()
    for _ in range(steps):
        cur_obs = obs
        if rng_n is not None and temp_cols is not None:
            cur_obs = np.array(obs, copy=True)
            cur_obs[temp_cols] = cur_obs[temp_cols] + rng_n.normal(0.0, obs_noise_k, size=temp_cols.size)
        act = pol.get_action(cur_obs)
        step_out = env.step(act)
        if isinstance(step_out, tuple):
            obs = step_out[0]
            total_r += float(step_out[1])
            info = step_out[4] if len(step_out) >= 5 and isinstance(step_out[4], dict) else {}
        else:
            obs = step_out.observation
            total_r += float(step_out.reward)
            info = {}
        rr = getattr(env, "reward_response", None) or getattr(getattr(env, "unwrapped", None), "reward_response", None) or info.get("reward_response")
        if rr is not None:
            p_term += abs(float(getattr(rr, "normalized_productivity_regret", 0.0))) * 0.6
            e_term += float(getattr(rr, "normalized_energy_cost", 0.0)) * 0.2
            c_term += float(getattr(rr, "normalized_carbon_emission", 0.0)) * 0.2
        elif "reward_components" in info and isinstance(info["reward_components"], dict):
            rc = info["reward_components"]
            p_term += abs(float(rc.get("normalized_productivity_regret", 0.0))) * 0.6
            e_term += float(rc.get("normalized_energy_cost", 0.0)) * 0.2
            c_term += float(rc.get("normalized_carbon_emission", 0.0)) * 0.2

    elapsed = time.time() - t0
    stats = dict(getattr(primary, "stats", {}))
    return {
        "building": building,
        "weather": weather,
        "station": weather.split("_")[0],
        "policy": policy_name,
        "steps": steps,
        "loss": -total_r / steps,
        "comfort_loss": p_term / steps,
        "energy_loss": e_term / steps,
        "carbon_loss": c_term / steps,
        "guarded_steps": int(pol.guarded_steps),
        "elapsed_sec": round(elapsed, 2),
        "stats": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in stats.items()},
    }


def run_ab_suite(
    data_dir: pathlib.Path,
    out_file: pathlib.Path,
    panel_names: list[str],
    policies: dict[str, str],
    base_policy: str,
    steps: int = 8640,
    max_workers: int | None = None,
    shuffle_meta: bool = False,
    obs_noise_k: float = 0.0,
) -> dict[str, Any]:
    """Run all policies across all panels in parallel spawn workers and compute paired stats."""
    t_start = time.time()
    work_dir = pathlib.Path(tempfile.gettempdir()) / "_ood_work"  # keep 100 MB .npy maps out of Kaggle output downloads
    work_dir.mkdir(parents=True, exist_ok=True)
    workers = max_workers or min(4, os.cpu_count() or 2)
    ctx = mp.get_context("spawn")

    suite: dict[str, Any] = {
        "steps": steps,
        "base_policy": base_policy,
        "shuffle_meta": shuffle_meta,
        "obs_noise_k": obs_noise_k,
        "workers": workers,
        "panels": {},
    }
    for pname in panel_names:
        tp = time.time()
        print(f"=== PANEL {pname} (building configs...) ===", flush=True)
        scenarios = build_panel_configs(data_dir, work_dir, pname)
        print(f"  {len(scenarios)} scenarios x {len(policies)} policies = {len(scenarios)*len(policies)} runs ({steps} steps)", flush=True)
        jobs = [
            (str(data_dir), b, w, cfg_dir, pol_name, expr, steps, shuffle_meta, obs_noise_k)
            for b, w, cfg_dir in scenarios
            for pol_name, expr in policies.items()
        ]
        rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_eval_one_worker, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                twin_note = ""
                if "twin_rmse_k" in r.get("stats", {}):
                    twin_note = f" tw={r['stats'].get('twin_active_steps', 0)}/{r['stats'].get('twin_rmse_k', 999):.3f}K topo={r['stats'].get('has_topology', '?')}"
                dev_note = f" maxD={r['stats'].get('max_occ_dev_k', 0):.2f}K" if "max_occ_dev_k" in r.get("stats", {}) else ""
                if "error" in r:
                    print(f"  [{pname}] {r['policy']:18s} {r['building']}/{r['weather']:13s} ERROR={r['error']}", flush=True)
                else:
                    print(
                        f"  [{pname}] {r['policy']:18s} {r['building']}/{r['weather']:13s} "
                        f"loss={r['loss']:.5f} (C={r['comfort_loss']:.5f} E={r['energy_loss']:.5f} K={r['carbon_loss']:.5f}) "
                        f"minT={r['stats'].get('min_zone_temp_k', 0)-273.15:5.1f}C g={r['guarded_steps']} {r['elapsed_sec']:.1f}s{dev_note}{twin_note}",
                        flush=True,
                    )
                # Persist partial results incrementally so a late failure never loses completed runs
                out_file.write_text(json.dumps({**suite, "_partial_panel": pname, "_partial_rows": rows}, indent=2, default=str), encoding="utf-8")

        # Paired summaries vs base_policy (skip any errored scenario across all policies for fair pairing)
        ok_rows = [r for r in rows if "error" not in r and np.isfinite(r["loss"])]
        by_pol: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        for r in ok_rows:
            by_pol.setdefault(r["policy"], {})[(r["building"], r["weather"])] = r
        keys = sorted(set.intersection(*(set(by_pol.get(pn, {}).keys()) for pn in policies))) if policies else []
        if not keys:
            suite["panels"][pname] = {"n_scenarios": 0, "elapsed_sec": round(time.time() - tp, 1), "summaries": {}, "rows": rows}
            continue
        base_losses = [by_pol[base_policy][k]["loss"] for k in keys]
        bldgs = [k[0] for k in keys]
        summaries: dict[str, Any] = {}
        for pol_name in policies:
            losses = [by_pol[pol_name][k]["loss"] for k in keys]
            ps = paired_summary(losses, base_losses, buildings=bldgs) if pol_name != base_policy else {"n": len(keys), "mean_a": float(np.mean(losses)), "mean_d": 0.0, "rel_pct": 0.0}
            ps["guarded_total"] = int(sum(by_pol[pol_name][k]["guarded_steps"] for k in keys))
            ps["min_temp_c"] = float(min(by_pol[pol_name][k]["stats"].get("min_zone_temp_k", 999.0) for k in keys) - 273.15)
            ps["comfort_share_pct"] = float(100.0 * sum(by_pol[pol_name][k]["comfort_loss"] for k in keys) / max(1e-12, sum(losses)))
            summaries[pol_name] = ps
            print(
                f"  >>> SUMMARY [{pname}] {pol_name:18s}: mean={ps['mean_a']:.6f} d={ps['mean_d']:+.6f} ({ps['rel_pct']:+.2f}%) "
                f"W={ps.get('wins','-')}/{ps['n']} g={ps['guarded_total']} minT={ps['min_temp_c']:.1f}C "
                f"CI=[{ps.get('ci95_lo',0):+.6f},{ps.get('ci95_hi',0):+.6f}]",
                flush=True,
            )

        suite["panels"][pname] = {
            "n_scenarios": len(keys),
            "elapsed_sec": round(time.time() - tp, 1),
            "summaries": summaries,
            "rows": sorted(rows, key=lambda x: (x["policy"], x["building"], x["weather"])),
        }

    suite["total_elapsed_sec"] = round(time.time() - t_start, 1)
    out_file.write_text(json.dumps(suite, indent=2, default=str), encoding="utf-8")
    print(f"ALL DONE in {suite['total_elapsed_sec']:.1f}s -> {out_file}", flush=True)
    return suite
