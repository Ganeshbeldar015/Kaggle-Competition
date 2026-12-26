"""Build fast CPU screening notebook (novartis-bc-v7-pfn-screen):
Evaluates TabPFN v2 (n_est=1) and SurvivalPFN v0.1 on Repeat 0 (5 folds) against exact v6 baselines.
Runs immediately on Kaggle CPU (enable_gpu=False, Internet OFF) without waiting in GPU queue.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_v7_tabpfn_kaggle import build as build_v7_gpu

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "novartis_v7_cpu_screen"


def build() -> Path:
    src_nb = json.loads(build_v7_gpu().read_text(encoding="utf-8"))
    # Switch the runner cell to fast 5-fold (repeat 0) screening and n_est=1
    runner = "".join(src_nb["cells"][-1]["source"])
    runner = runner.replace("n_splits=5, n_repeats=5, seed=42)", "n_splits=5, n_repeats=1, seed=42)")
    runner = runner.replace("n_est=4", "n_est=1")
    runner = runner.replace("n_boot=2000", "n_boot=1000")
    # Keep 2 fastest horizons for TabPFN classifier screen + 1 survivalpfn landmark check + print exact wall time
    runner = runner.replace("horizons=(250.0, 400.0, 600.0, 900.0)", "horizons=(365.0, 730.0)")
    runner = runner.replace(
        'run_tabpfn_reg("tabpfn_mart_cmp", "cmp_nan", c_cmp_nan, tgt_martingale, n_est=1)',
        'run_tabpfn_reg("tabpfn_mart_cmp", "cmp_nan", c_cmp_nan, tgt_martingale, n_est=1)\n    # skip extra redundant regs if CPU time tight',
    )
    src_nb["cells"][-1]["source"] = [l + "\n" for l in runner.splitlines()]
    src_nb["cells"][0]["source"] = [
        "# Novartis Breast Cancer — v7 Fast CPU Screen (`TabPFN v2` + `SurvivalPFN v0.1` vs `v6`, 5-fold Repeat 0)\n"
    ]

    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = NB_DIR / "novartis_v7_cpu_screen.ipynb"
    nb_path.write_text(json.dumps(src_nb, indent=2), encoding="utf-8")
    meta = {
        "id": "ganeshbeldar/novartis-bc-v7-pfn-screen",
        "title": "novartis-bc-v7-pfn-screen",
        "code_file": "novartis_v7_cpu_screen.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "leoprovorov/survivalpfn-v01-offline",
            "prvsiyan/tabpfn-offline-wheels",
        ],
        "competition_sources": ["novartis-breastcancer"],
        "kernel_sources": [],
        "model_sources": [
            "prior-labsai/tabpfn-v2-models/Other/default/1",
        ],
    }
    (NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    print("Generated:", build())
