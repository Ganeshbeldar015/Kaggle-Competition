"""Bundle Smart-Buildings-2026 modular src/ policies into standalone offline Kaggle kernels."""

from __future__ import annotations

import ast
import json
import pathlib
import re

SRC_DIR = pathlib.Path(__file__).resolve().parent


def _strip_local_imports(code: str) -> str:
    """Inline-bundle helper: drop relative imports and __future__ annotations."""
    lines = []
    for ln in code.splitlines():
        if re.match(r"^\s*from\s+\.(metadata|safety|stats|policy_hbd|policy_fdm_twin|policy_mpc_arx|ab_harness)\s+import\s+", ln):
            continue
        if ln.strip() == "from __future__ import annotations":
            continue
        lines.append(ln)
    return "\n".join(lines)


def build_bundle_code(modules: list[str]) -> str:
    parts = []
    for mod in modules:
        text = (SRC_DIR / mod).read_text(encoding="utf-8")
        parts.append(f"# ===== INLINED: {mod} =====\n" + _strip_local_imports(text) + "\n")
    return "\n".join(parts)


def write_kaggle_kernel(
    out_dir: pathlib.Path,
    slug: str,
    title: str,
    script_body: str,
    dataset_sources: list[str] | None = None,
    enable_gpu: bool = False,
) -> pathlib.Path:
    ast.parse(script_body)  # fail locally on any syntax error before pushing
    out_dir.mkdir(parents=True, exist_ok=True)
    code_name = f"{slug.replace('-', '_')}.py"
    (out_dir / code_name).write_text(script_body, encoding="utf-8")
    meta = {
        "id": f"ganeshbeldar/{slug}",
        "title": title,
        "code_file": code_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": enable_gpu,
        "enable_internet": False,
        "dataset_sources": dataset_sources or [],
        "competition_sources": ["neurips-2026-smart-buildings"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir / code_name


def make_submit_script(modules: list[str], policy_expr: str) -> str:
    bundle = build_bundle_code(modules)
    tail = f"""
# ===== KAGGLE INFERENCE SERVER =====
import sys
from pathlib import Path
from kaggle_evaluation import smart_buildings_inference_server

DATA_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (DATA_DIR / "kaggle_evaluation").exists():
    DATA_DIR = next(p for p in Path("/kaggle/input").glob("*smart*") if (p / "kaggle_evaluation").exists())
sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(DATA_DIR / "kaggle_evaluation"))


class SubmissionPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        primary = {policy_expr}
        self._guarded = GuardedPolicy(
            primary=primary,
            n_continuous=int(building_meta_data["n_continuous_action"]),
            n_discrete=int(building_meta_data["n_discrete_action"]),
            valve_slots=primary.valve_slot,
            action_spec=action_spec,
        )

    def get_action(self, obs):
        return self._guarded.get_action(obs)


def make_ab_script(
    modules: list[str],
    panel_names: list[str],
    policies: dict[str, str],
    base_policy: str,
    steps: int = 8640,
    shuffle_meta: bool = False,
    obs_noise_k: float = 0.0,
    out_name: str = "ab_results.json",
) -> str:
    prefix = """from __future__ import annotations

import os
import sys
from pathlib import Path
_DATA_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (_DATA_DIR / "kaggle_evaluation").exists():
    _DATA_DIR = next(p for p in Path("/kaggle/input").glob("*smart*") if (p / "kaggle_evaluation").exists())
sys.path.insert(0, str(_DATA_DIR))
sys.path.insert(0, str(_DATA_DIR / "kaggle_evaluation"))
"""
    bundle = build_bundle_code(modules)
    tail = f"""
if __name__ == "__main__":
    run_ab_suite(
        data_dir=_DATA_DIR,
        out_file=Path("/kaggle/working/{out_name}"),
        panel_names={panel_names!r},
        policies={policies!r},
        base_policy={base_policy!r},
        steps={steps!r},
        shuffle_meta={shuffle_meta!r},
        obs_noise_k={obs_noise_k!r},
    )
"""
    return prefix + "\n" + bundle + tail


if __name__ == "__main__":
    smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
        competition_data_folder=str(DATA_DIR)
    )
"""
    # Ensure sys.path setup runs before importing kaggle_evaluation
    prefix = """from __future__ import annotations

import sys
from pathlib import Path
_DATA_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (_DATA_DIR / "kaggle_evaluation").exists():
    _DATA_DIR = next(p for p in Path("/kaggle/input").glob("*smart*") if (p / "kaggle_evaluation").exists())
sys.path.insert(0, str(_DATA_DIR))
sys.path.insert(0, str(_DATA_DIR / "kaggle_evaluation"))
"""
    return prefix + "\n" + bundle + tail


def make_ab_script(
    modules: list[str],
    panel_names: list[str],
    policies: dict[str, str],
    base_policy: str,
    steps: int = 8640,
    shuffle_meta: bool = False,
    obs_noise_k: float = 0.0,
    out_name: str = "ab_results.json",
) -> str:
    prefix = """from __future__ import annotations

import os
import sys
from pathlib import Path
_DATA_DIR = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
if not (_DATA_DIR / "kaggle_evaluation").exists():
    _DATA_DIR = next(p for p in Path("/kaggle/input").glob("*smart*") if (p / "kaggle_evaluation").exists())
sys.path.insert(0, str(_DATA_DIR))
sys.path.insert(0, str(_DATA_DIR / "kaggle_evaluation"))
"""
    bundle = build_bundle_code(modules)
    tail = f"""
if __name__ == "__main__":
    run_ab_suite(
        data_dir=_DATA_DIR,
        out_file=Path("/kaggle/working/{out_name}"),
        panel_names={panel_names!r},
        policies={policies!r},
        base_policy={base_policy!r},
        steps={steps!r},
        shuffle_meta={shuffle_meta!r},
        obs_noise_k={obs_noise_k!r},
    )
"""
    return prefix + "\n" + bundle + tail


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--params-json", default="{}")
    args = ap.parse_args()
    params = json.loads(args.params_json)
    expr = f"HBDPolicy(building_meta_data, action_spec, params={params!r})"
    code = make_submit_script(["metadata.py", "safety.py", "policy_hbd.py"], expr)
    p = write_kaggle_kernel(pathlib.Path(args.out), args.slug, args.slug, code)
    print(f"wrote {p}")
