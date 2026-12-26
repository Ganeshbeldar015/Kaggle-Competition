"""k01b_sim_inspect: Inspect exact live simulator equations, metadata structure,
zone_map convention, reward decomposition, and run fresh pid_water + smoke timing.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import pathlib
import sys
import time

import numpy as np

DATA_DIR = pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
OUT_DIR = pathlib.Path("/kaggle/working")
sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(DATA_DIR / "kaggle_evaluation"))

from smart_buildings import evaluate as ev


def run_cfg(args):
    cfg_dir_str, policy_name, steps = args
    os.chdir(DATA_DIR)
    sys.path.insert(0, str(DATA_DIR))
    from smart_buildings import evaluate as ev_w
    import tempfile
    cfg_dir = pathlib.Path(cfg_dir_str)
    env = ev_w.load_hybrid_environment(str(cfg_dir / "config.gin"))
    with tempfile.TemporaryDirectory() as td:
        meta = ev_w.create_building_meta_data(env, pathlib.Path(td))
    spec = env.action_spec()
    pol = ev_w.POLICY_MAP[policy_name](meta, spec)
    rst = env.reset()
    obs = rst[0] if isinstance(rst, tuple) else (rst.observation if hasattr(rst, "observation") else rst)
    total_r = 0.0
    for _ in range(steps):
        act = pol.get_action(obs)
        step_out = env.step(act)
        if isinstance(step_out, tuple):
            obs = step_out[0]
            total_r += float(step_out[1])
        else:
            obs = step_out.observation
            total_r += float(step_out.reward)
    return {
        "building": cfg_dir.parent.name,
        "weather": cfg_dir.name,
        "policy": policy_name,
        "steps": steps,
        "total_reward": total_r,
        "loss": -total_r / steps,
    }


def main():
    t0 = time.time()
    sb = DATA_DIR / "smart_buildings"
    sim_dir = sb / "smart_control" / "simulator"
    os.chdir(DATA_DIR)  # config.gin uses relative floor_plan.npy paths

    # Dump key simulator files into /kaggle/working/sim_src_dump.txt for exact Family B math
    parts = []
    for rel in [
        "smart_control/simulator/simulator_flexible_floor_plan.py",
        "smart_control/simulator/boiler.py",
        "smart_control/simulator/hot_water_system.py",
        "smart_control/simulator/air_handler.py",
        "smart_control/simulator/vav.py",
        "smart_control/simulator/building.py",
        "smart_control/simulator/finite_difference_solver.py",
        "smart_control/utils/materials.py",
        "smart_control/reward/setpoint_energy_carbon_regret.py",
        "run_floor_generator.py",
        "run_scenario_generator.py",
    ]:
        p = sb / rel
        if p.exists():
            parts.append(f"\n\n===== FILE: {rel} ({p.stat().st_size} bytes) =====\n")
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    # List all files in simulator/
    sim_files = sorted(str(p.relative_to(sb)) for p in sim_dir.rglob("*.py")) if sim_dir.exists() else []
    rew_files = sorted(str(p.relative_to(sb)) for p in (sb / "smart_control" / "reward").rglob("*.py")) if (sb / "smart_control" / "reward").exists() else []
    (OUT_DIR / "sim_src_dump.txt").write_text("".join(parts), encoding="utf-8")

    # Inspect metadata & zone_map on all 6 shipped buildings
    cfgs = sorted(ev.discover_config_dirs(sb / "training_scenarios"))
    print(f"Discovered {len(cfgs)} config dirs", flush=True)
    b_stats = {}
    sample_meta = {}
    import tempfile
    import gin
    for cfg in cfgs:
        bname = cfg.parent.name
        if bname in b_stats:
            continue
        gin.clear_config()
        env = ev.load_hybrid_environment(str(cfg / "config.gin"))
        with tempfile.TemporaryDirectory() as td:
            meta = ev.create_building_meta_data(env, pathlib.Path(td))
        spec = env.action_spec()
        zm = np.asarray(meta["zone_map"]) if meta.get("zone_map") is not None else None
        vals, cnts = np.unique(zm, return_counts=True) if zm is not None else ([], [])
        # Check whether zone_map uses 0=interior, 1=wall, 2=exterior or room ids
        b_stats[bname] = {
            "n_ahus": len(meta["temp_indices"]),
            "n_zones": len(meta["zone_temp_indices"]),
            "n_obs": len(meta["observation_field_names"]),
            "n_cont": int(meta["n_continuous_action"]),
            "n_disc": int(meta["n_discrete_action"]),
            "zm_shape": list(zm.shape) if zm is not None else None,
            "zm_unique_counts": {int(v): int(c) for v, c in zip(vals, cnts)},
            "comfort_window": [float(x) for x in meta["comfort_temp_window"]],
            "morning_start_hour": meta.get("morning_start_hour"),
            "evening_start_hour": meta.get("evening_start_hour"),
        }
        if not sample_meta:
            sample_meta = {
                "keys": sorted(meta.keys()),
                "temp_indices": [int(x) for x in meta["temp_indices"]],
                "pressure_indices": [int(x) for x in meta["pressure_indices"]],
                "recirculation_indices": [int(x) for x in meta["recirculation_indices"]],
                "water_indices": [int(x) for x in meta["water_indices"]],
                "ahu_zone_assignments": meta.get("ahu_zone_assignments"),
                "zone_action_sample": dict(list(meta["zone_action_indices"].items())[:3]),
                "obs_names_head": list(meta["observation_field_names"][:20]),
                "obs_names_tail": list(meta["observation_field_names"][-20:]),
                "act_norm_keys": sorted((meta.get("action_normalization_metadata") or {}).keys())[:25],
                "obs_norm_keys": sorted((meta.get("observation_normalization_metadata") or {}).keys())[:25],
                "cont_spec": [list(spec["continuous_action"].shape), float(np.min(spec["continuous_action"].low)), float(np.max(spec["continuous_action"].high))],
                "disc_spec": [list(spec["discrete_action"].shape), int(np.min(spec["discrete_action"].low)), int(np.max(spec["discrete_action"].high))],
                "extra_scalars": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))},
            }

    # Check simulator heating_type / boiler config lines in one config.gin
    gin_sample = (cfgs[0] / "config.gin").read_text(encoding="utf-8", errors="ignore")

    # Save partial metadata report immediately before launching parallel rollouts
    (OUT_DIR / "k01b_meta.json").write_text(json.dumps({
        "cpu_count": os.cpu_count(),
        "sim_files": sim_files,
        "reward_files": rew_files,
        "buildings_stats": b_stats,
        "sample_meta": sample_meta,
        "gin_sample": gin_sample[:3000],
    }, indent=2, default=str), encoding="utf-8")

    # Probe 100 steps on 1 scenario + full 8640-step run on 6 representative station/building pairs (fast & exact)
    import gin
    gin.clear_config()
    tp = time.time()
    # Note: reset gin inside worker process via spawn; probe all 30 with ProcessPoolExecutor
    rep_cfgs = []
    seen_st = set()
    for c in cfgs:
        st = c.name.split("_")[0]
        if st not in seen_st:
            rep_cfgs.append(c)
            seen_st.add(st)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    workers = min(4, os.cpu_count() or 2)
    results = []
    print(f"Running {len(rep_cfgs)} rep + remaining {len(cfgs)-len(rep_cfgs)} pid_water (8640 steps) on {workers} spawn workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = [ex.submit(run_cfg, (str(c), "pid_water", 8640)) for c in cfgs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"  {r['building']}/{r['weather']}: {r['loss']:.5f}", flush=True)
    sec0 = (time.time() - tp) / max(1, len(results))
    results.sort(key=lambda r: (r["building"], r["weather"]))
    mean_pw = float(np.mean([r["loss"] for r in results]))

    # Compare vs stale shipped baseline_returns.json
    br_path = sb.parent / "baseline_returns.json"
    stale_mean = None
    if br_path.exists():
        br = json.loads(br_path.read_text())
        vals = [-(br[f"{r['building']}/{r['weather']}"]["pid_water"]) / 8640.0 for r in results if f"{r['building']}/{r['weather']}" in br]
        stale_mean = float(np.mean(vals)) if vals else None

    report = {
        "cpu_count": os.cpu_count(),
        "sim_files": sim_files,
        "reward_files": rew_files,
        "buildings_stats": b_stats,
        "sample_meta": sample_meta,
        "gin_sample": gin_sample[:3000],
        "pid_water_timing_sec": round(sec0, 2),
        "pid_water_30_mean_loss": mean_pw,
        "stale_pid_water_30_mean_loss": stale_mean,
        "pid_water_30": results,
    }
    (OUT_DIR / "k01b_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.1f}s | pid_water live={mean_pw:.6f} (stale={stale_mean})", flush=True)


if __name__ == "__main__":
    main()
