from __future__ import annotations
import json, pathlib, yaml, os
import numpy as np
import pandas as pd

DATA_DIR = pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (DATA_DIR / "smart_buildings").exists():
    DATA_DIR = next(p for p in pathlib.Path("/kaggle/input").glob("*smart*") if (p / "smart_buildings").exists())
wdir = DATA_DIR / "smart_buildings" / "weather"
sample_yaml = next(sorted(wdir.glob("*.yaml")).__iter__())
out = {"sample_yaml_name": sample_yaml.name, "sample_yaml": sample_yaml.read_text(encoding="utf-8")[:1500], "csv_files": sorted(p.name for p in (wdir / "csv").glob("*"))[:20] if (wdir / "csv").exists() else []}
rows = []
for wp in sorted(wdir.glob("*.yaml")):
    txt = wp.read_text(encoding="utf-8")
    d = yaml.safe_load(txt)
    row = {"name": wp.stem, "keys": list(d.keys()) if isinstance(d, dict) else []}
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (str, int, float)) and len(str(v)) < 120:
                row[k] = v
        # Resolve CSV path if present
        cp = d.get("csv_path") or d.get("weather_csv") or d.get("data_path") or d.get("filepath") or d.get("file")
        if isinstance(cp, str):
            for cand in [DATA_DIR / cp, DATA_DIR / "smart_buildings" / cp, wdir / cp, wdir / "csv" / pathlib.Path(cp).name]:
                if cand.exists():
                    df = pd.read_csv(cand)
                    row["csv_cols"] = list(df.columns)[:12]
                    start = d.get("start_timestamp") or d.get("start")
                    tcol = next((c for c in df.columns if "temp" in c.lower() or "dry" in c.lower() or c.lower() in ("t", "t_out", "oat")), None)
                    dcol = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
                    if tcol and dcol and start:
                        try:
                            ts = pd.to_datetime(df[dcol])
                            s0 = pd.Timestamp(start)
                            s1 = s0 + pd.Timedelta(days=30)
                            if getattr(ts.dt, "tz", None) is not None and s0.tz is None:
                                ts = ts.dt.tz_localize(None)
                            sub = df[(ts >= s0) & (ts < s1)][tcol]
                            if len(sub) > 10:
                                row["win_mean"] = round(float(sub.mean()), 2)
                                row["win_min"] = round(float(sub.min()), 2)
                                row["win_max"] = round(float(sub.max()), 2)
                        except Exception as e:
                            row["slice_err"] = str(e)
                    if tcol and "win_mean" not in row:
                        row["full_mean"] = round(float(df[tcol].mean()), 2)
                    break
    rows.append(row)
out["rows"] = rows
pathlib.Path("/kaggle/working/k01e_weather_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("WROTE", len(rows), "weather entries")
for r in rows[:8]:
    print(r)
