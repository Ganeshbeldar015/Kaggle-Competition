"""Generate staged Kaggle CPU A/B kernels cleanly from src/ (zero local simulation)."""

from __future__ import annotations

import pathlib

from src.build_kernel import make_ab_script, write_kaggle_kernel

ROOT = pathlib.Path(__file__).resolve().parents[1]
KERNELS = ROOT / "kernels"

A0 = {}
A1 = {
    "gain_clamp": (0.55, 1.80),
    "holiday_safe_lead": True,
    "lead_trim_steps": 0.0,
    "per_ahu_lead": True,
    "lead_decay": 0.92,
    "skip_last_cmd": True,
}
A2 = {
    **A1,
    "pump_safety": 1.001,
    "round_up_f32": True,
    "dispatch_polish": True,
    "hw_active": 322.0,
    "hw_idle": 313.0,
}
A3 = {
    **A2,
    "night_flush": True,
    "occ_vote_exclude_released": True,
    "occ_bayesian": True,
}


def main() -> None:
    mods = ["metadata.py", "safety.py", "stats.py", "policy_hbd.py", "policy_fdm_twin.py", "policy_mpc_arx.py", "ab_harness.py"]

    # k04: Family A progressive isolated ablations on strictly unseen rescaled OOD-Confirm (14 scenarios, 30 days)
    code_k04 = make_ab_script(
        modules=mods,
        panel_names=["ood_confirm"],
        policies={
            "A0_base": f"HBDPolicy(building_meta_data, action_spec, params={A0!r})",
            "A1_timing_clamp": f"HBDPolicy(building_meta_data, action_spec, params={A1!r})",
            "A2_pump_polish": f"HBDPolicy(building_meta_data, action_spec, params={A2!r})",
            "A3_flush_bayes": f"HBDPolicy(building_meta_data, action_spec, params={A3!r})",
        },
        base_policy="A0_base",
        steps=8640,
        out_name="k04_ab_family_a.json",
    )
    p4 = write_kaggle_kernel(KERNELS / "k04_ab_family_a", "sb26-k04-ab-family-a", "sb26-k04-ab-family-a", code_k04)
    print(f"wrote {p4}")

    # k05: Head-to-head Family A3 vs Family B (FDM Twin) vs Family C (MPC-ARX) on OOD-Confirm + Harsh-Cold
    code_k05 = make_ab_script(
        modules=mods,
        panel_names=["ood_confirm", "harsh_cold"],
        policies={
            "A3_hbd_full": f"HBDPolicy(building_meta_data, action_spec, params={A3!r})",
            "B0_fdm_twin": "FDMTwinPolicy(building_meta_data, action_spec)",
            "C0_mpc_arx": "MPCARXPolicy(building_meta_data, action_spec)",
        },
        base_policy="A3_hbd_full",
        steps=8640,
        out_name="k05_ab_families.json",
    )
    p5 = write_kaggle_kernel(KERNELS / "k05_ab_families", "sb26-k05-ab-families", "sb26-k05-ab-families", code_k05)
    print(f"wrote {p5}")

    # k06: Fast exact-parity (zone_map loaded + BLAS=1) 6-climate unseen benchmark (18 full 30-day runs ~45-60 min)
    code_k06 = make_ab_script(
        modules=mods,
        panel_names=["confirm_6"],
        policies={
            "A0_base": f"HBDPolicy(building_meta_data, action_spec, params={A0!r})",
            "A3_hbd_full": f"HBDPolicy(building_meta_data, action_spec, params={A3!r})",
            "B1_fdm_twin": "FDMTwinPolicy(building_meta_data, action_spec)",
        },
        base_policy="A0_base",
        steps=8640,
        out_name="k06_fast_parity_ab.json",
    )
    p6 = write_kaggle_kernel(KERNELS / "k06_fast_parity_ab", "sb26-k06-fast-parity-ab", "sb26-k06-fast-parity-ab", code_k06)
    print(f"wrote {p6}")


if __name__ == "__main__":
    main()
