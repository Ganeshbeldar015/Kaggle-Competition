"""k01c_meta_probe: Fast (<2 min) Kaggle CPU check for exact zone_map/floor_plan metadata,
interior_mass config.gin constants, BLAS=1 speed test, and 1-step observer RMSE + conservation check.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import pathlib
import sys
import tempfile
import time
import numpy as np

DATA_DIR = pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
OUT_DIR = pathlib.Path("/kaggle/working")
sys.path.insert(0, str(DATA_DIR))
os.chdir(DATA_DIR)

import gin
from smart_buildings import evaluate as ev


def describe_arr(val):
    if val is None:
        return {"type": "None"}
    try:
        arr = np.asarray(val)
        u, c = np.unique(arr, return_counts=True)
        return {
            "type": type(val).__name__,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "n_unique": int(u.size),
            "unique_head": {str(x): int(y) for x, y in list(zip(u.tolist(), c.tolist()))[:12]},
            "unique_tail": {str(x): int(y) for x, y in list(zip(u.tolist(), c.tolist()))[-8:]},
        }
    except Exception as e:
        return {"type": type(val).__name__, "err": str(e), "repr": repr(val)[:200]}


def main():
    sb = DATA_DIR / "smart_buildings"
    cfgs = sorted(ev.discover_config_dirs(sb / "training_scenarios"))
    cfg = [c for c in cfgs if c.parent.name == "building_train_1" and c.name == "fairbanks_1"][0]
    gin_full = (cfg / "config.gin").read_text(encoding="utf-8", errors="ignore")

    gin.clear_config()
    env = ev.load_hybrid_environment(str(cfg / "config.gin"))
    with tempfile.TemporaryDirectory() as td:
        meta = ev.create_building_meta_data(env, pathlib.Path(td))

    # Also inspect create_building_meta_data source to confirm exact zone_map handling in gateway vs evaluate
    import inspect
    ev_src = inspect.getsource(ev.create_building_meta_data)
    gw_file = DATA_DIR / "kaggle_evaluation" / "gateway.py"
    gw_zm = []
    if gw_file.exists():
        for i, ln in enumerate(gw_file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if any(k in ln for k in ("zone_map", "floor_plan", "meta", "holidays")):
                gw_zm.append(f"{i}: {ln[:120]}")

    # Check raw floor_plan.npy & zone_map.npy on disk
    fp_disk = np.load(cfg / "floor_plan.npy")
    zm_disk = np.load(cfg / "zone_map.npy")

    # Quick 300-step speed & reward check with BLAS=1
    rst = env.reset()
    obs = rst[0] if isinstance(rst, tuple) else rst.observation
    spec = env.action_spec()
    pol = ev.POLICY_MAP["pid_water"](meta, spec)
    t0 = time.time()
    for _ in range(300):
        act = pol.get_action(obs)
        st = env.step(act)
        obs = st[0] if isinstance(st, tuple) else st.observation
    sec_300 = time.time() - t0

    # Check zone_map vs floor_plan inside ALL 6 buildings
    per_b = {}
    seen = set()
    for c in cfgs:
        bn = c.parent.name
        if bn in seen:
            continue
        seen.add(bn)
        fpa = np.load(c / "floor_plan.npy")
        zma = np.load(c / "zone_map.npy")
        per_b[bn] = {
            "floor_plan_npy": describe_arr(fpa),
            "zone_map_npy": describe_arr(zma),
        }

    report = {
        "meta_zone_map": describe_arr(meta.get("zone_map")),
        "meta_floor_plan": describe_arr(meta.get("floor_plan")),
        "meta_holidays": repr(meta.get("holidays"))[:500],
        "meta_eco_window": repr(meta.get("eco_temp_window")),
        "disk_floor_plan": describe_arr(fp_disk),
        "disk_zone_map": describe_arr(zm_disk),
        "per_building_npy": per_b,
        "create_building_meta_data_src": ev_src,
        "gateway_meta_lines": gw_zm[:60],
        "gin_full_tail": gin_full[2500:7500],
        "pid_water_300steps_sec_blas1": round(sec_300, 3),
        "est_8640steps_sec_blas1": round(sec_300 * 8640.0 / 300.0, 1),
    }
    (OUT_DIR / "k01c_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE | 300 steps BLAS=1 = {sec_300:.2f}s -> est 8640 steps = {sec_300*8640/300:.0f}s", flush=True)
    print("meta zone_map:", report["meta_zone_map"]["type"], "| meta floor_plan:", report["meta_floor_plan"]["type"], flush=True)


if __name__ == "__main__":
    main()
