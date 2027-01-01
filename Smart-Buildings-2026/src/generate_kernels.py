"""Generate staged Kaggle CPU A/B kernels cleanly from src/ (zero local simulation)."""

from __future__ import annotations

import pathlib
import sys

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

    A4 = {**A3, "electric_weight": 1.95, "hw_idle": 310.0}
    A5 = {**A4, "hw_active": 350.0}
    A6 = {**A5, "heating_p_polish": True}
    B2_P = {"electric_weight": 1.95, "hw_active": 350.0, "hw_idle": 310.0, "heating_p_polish": True}

    A7 = {**A3, "occ_bayesian_multi": True}
    A8 = {**A7, "occ_bayesian_all_temps": True}
    A9 = {**A8, "electric_weight": 1.95, "hw_idle": 310.0, "hw_active": 350.0, "heating_p_polish": True}

    A10_314 = {**A7, "electric_weight": 1.95, "hw_idle": 310.0, "hw_active": 314.0, "heating_p_polish": True}
    A10_322 = {**A10_314, "hw_active": 322.0}
    A10_332 = {**A10_314, "hw_active": 332.0}
    B4_P = {"electric_weight": 1.95, "hw_idle": 310.0, "hw_active": 322.0, "heating_p_polish": True, "occ_bayesian_multi": True}

    M8 = {**A7, "electric_weight": 1.95, "hw_idle": 310.0, "hw_active": 322.0, "mass_w_per_m2k": 8.0}
    M12 = {**M8, "mass_w_per_m2k": 12.0}
    M16 = {**M8, "mass_w_per_m2k": 16.0}
    B5_P = {"electric_weight": 1.95, "hw_idle": 310.0, "hw_active": 322.0, "mass_w_per_m2k": 8.0, "occ_bayesian_multi": True}

    A12 = {**A7, "hw_adaptive": True, "electric_weight": 1.95, "hw_idle": 310.0, "heating_p_polish": True}
    A13 = {**A12, "mass_w_per_m2k": 5.0, "occ_bayesian_all_temps": True, "occ_max_spread": 0.40}
    A14 = {**A13, "lead_max_hours": 4.5}

    A15 = {**A12, "lead_max_hours": 6.0}
    A16 = {**A15, "lead_max_hours": 10.0, "hw_adaptive_max": 348.0}
    A17 = {**A16, "engage_idle_miss": True}

    A18 = {**A15, "lead_hours_per_k": 0.16}
    A19 = {**A15, "lead_hours_per_k": 0.22}
    A20 = {**A15, "exact_recirc": True}

    A21 = {**A15, "exact_comfort_price": True}
    A22 = {**A21, "occ_bayesian_all_temps": True}
    A23 = {**A22, "occ_release_cold": 4.9}

    K13_BEST = {
        "mass_w_per_m2k": 9.9056,
        "mass_rate": 0.036,
        "disturbance_rate": 0.8,
        "gain_rate": 0.12,
        "base_margin": 0.0664,
        "margin_sigma": 2.2893,
        "lead_base_hours": 0.1261,
        "lead_hours_per_k": 0.144,
        "occ_max_spread": 0.55,
        "occ_bayes_odds": 503.4589,
    }
    A24_K13 = {**A20, **K13_BEST}
    A25_K13_M8 = {**A24_K13, "mass_w_per_m2k": 8.0, "occ_release_cold": 4.9}
    A26_STACK = {
        **A20,
        "occ_release_cold": 4.9,
        "occ_max_spread": 0.55,
        "occ_bayes_odds": 500.0,
        "disturbance_rate": 0.8,
        "gain_rate": 0.12,
        "mass_rate": 0.036,
        "lead_base_hours": 0.1261,
    }

    K19_BEST = {
        "occ_max_spread": 0.60,
        "disturbance_rate": 0.801,
        "gain_rate": 0.1001,
        "mass_w_per_m2k": 9.1587,
        "occ_release_cold": 3.2378,
        "occ_bayes_odds": 703.1184,
        "base_margin": 0.03,
        "lead_base_hours": 0.152,
    }
    A27_K19 = {**A24_K13, **K19_BEST}
    A28_BM06 = {**A27_K19, "base_margin": 0.06}
    A29_REL49 = {**A27_K19, "occ_release_cold": 4.9}

    A30_BM01 = {**A29_REL49, "base_margin": 0.01, "margin_sigma": 1.5}
    A31_REL80 = {**A30_BM01, "occ_release_cold": 8.0}
    A32_BM00 = {**A29_REL49, "base_margin": 0.0, "margin_sigma": 1.0}

    A33_REG = {
        **A29_REL49,
        "climate_regime": {
            "threshold_c": 2.0,
            "hysteresis_k": 4.0,
            "cold": {"base_margin": 0.01, "margin_sigma": 1.5, "occ_release_cold": 8.0},
            "mild": {"base_margin": 0.03, "margin_sigma": 2.2893, "occ_release_cold": 4.9},
        },
    }
    A34_REG_BM04 = {
        **A29_REL49,
        "climate_regime": {
            "threshold_c": 2.0,
            "hysteresis_k": 4.0,
            "cold": {"base_margin": 0.01, "margin_sigma": 1.5, "occ_release_cold": 8.0},
            "mild": {"base_margin": 0.04, "margin_sigma": 2.4, "occ_release_cold": 4.9},
        },
    }

    targets = set(sys.argv[1:]) or {"k04", "k05", "k06", "k07", "k08", "k09", "k10", "k11", "k12", "k14", "k15", "k16", "k17", "k18", "k20", "k21", "k22", "k23", "k24", "k25", "k26"}

    if "k04" in targets:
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

    if "k05" in targets:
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

    if "k06" in targets:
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

    if "k07" in targets:
        # k07: Exact config.gin physics upgrades (k01d-verified w_e=1.95, hw_idle=310, hw_active=350, heating_p_polish, FDM 10/2, MPC-ARX)
        code_k07 = make_ab_script(
            modules=mods,
            panel_names=["confirm_6"],
            policies={
                "A4_w_idle": f"HBDPolicy(building_meta_data, action_spec, params={A4!r})",
                "A5_hw350": f"HBDPolicy(building_meta_data, action_spec, params={A5!r})",
                "A6_ppolish": f"HBDPolicy(building_meta_data, action_spec, params={A6!r})",
                "B2_fdm_phys": f"FDMTwinPolicy(building_meta_data, action_spec, params={B2_P!r})",
                "C1_mpc_arx": f"MPCARXPolicy(building_meta_data, action_spec, params={B2_P!r})",
            },
            base_policy="A4_w_idle",
            steps=8640,
            out_name="k07_physics_upgrades_ab.json",
        )
        p7 = write_kaggle_kernel(KERNELS / "k07_physics_upgrades_ab", "sb26-k07-physics-upgrades-ab", "sb26-k07-physics-upgrades-ab", code_k07)
        print(f"wrote {p7}")

    if "k08" in targets:
        # k08: Validated confirm_6 (load_hybrid_environment guard + incremental save) comparing A3 vs A6 vs gated B3
        code_k08 = make_ab_script(
            modules=mods,
            panel_names=["confirm_6"],
            policies={
                "A3_hbd_full": f"HBDPolicy(building_meta_data, action_spec, params={A3!r})",
                "A6_ppolish": f"HBDPolicy(building_meta_data, action_spec, params={A6!r})",
                "B3_fdm_gated": f"FDMTwinPolicy(building_meta_data, action_spec, params={B2_P!r})",
            },
            base_policy="A3_hbd_full",
            steps=8640,
            out_name="k08_safe_parity_ab.json",
        )
        p8 = write_kaggle_kernel(KERNELS / "k08_safe_parity_ab", "sb26-k08-safe-parity-ab", "sb26-k08-safe-parity-ab", code_k08)
        print(f"wrote {p8}")

    if "k09" in targets:
        # k09: Isolated cap>=2 Bayesian + cold-weather Bayesian + full physics stack on true coldest unused winter + mild + hot
        code_k09 = make_ab_script(
            modules=mods,
            panel_names=["cap2_winter_4"],
            policies={
                "A3_base": f"HBDPolicy(building_meta_data, action_spec, params={A3!r})",
                "A7_bayes_multi": f"HBDPolicy(building_meta_data, action_spec, params={A7!r})",
                "A8_bayes_cold": f"HBDPolicy(building_meta_data, action_spec, params={A8!r})",
                "A9_full_phys": f"HBDPolicy(building_meta_data, action_spec, params={A9!r})",
            },
            base_policy="A3_base",
            steps=8640,
            out_name="k09_cap2_and_cold_ab.json",
        )
        p9 = write_kaggle_kernel(KERNELS / "k09_cap2_and_cold_ab", "sb26-k09-cap2-and-cold-ab", "sb26-k09-cap2-and-cold-ab", code_k09)
        print(f"wrote {p9}")

    if "k10" in targets:
        # k10: hw_active sweep (314 vs 322 vs 332; 350 rejected 0/4 in k07) + gated FDMTwin B4 on cap2_winter_4
        code_k10 = make_ab_script(
            modules=mods,
            panel_names=["cap2_winter_4"],
            policies={
                "A10_hw314": f"HBDPolicy(building_meta_data, action_spec, params={A10_314!r})",
                "A10_hw322": f"HBDPolicy(building_meta_data, action_spec, params={A10_322!r})",
                "A10_hw332": f"HBDPolicy(building_meta_data, action_spec, params={A10_332!r})",
                "B4_fdm_322": f"FDMTwinPolicy(building_meta_data, action_spec, params={B4_P!r})",
            },
            base_policy="A10_hw322",
            steps=8640,
            out_name="k10_hw_and_fdm_ab.json",
        )
        p10 = write_kaggle_kernel(KERNELS / "k10_hw_and_fdm_ab", "sb26-k10-hw-and-fdm-ab", "sb26-k10-hw-and-fdm-ab", code_k10)
        print(f"wrote {p10}")

    if "k11" in targets:
        # k11: Test effective lumped mass_w_per_m2k (8 vs 12 vs 16) + fixed FDMTwin B5 (fallback mass_w=8.0) on confirm_4_k08
        code_k11 = make_ab_script(
            modules=mods,
            panel_names=["confirm_4_k08"],
            policies={
                "M8_base": f"HBDPolicy(building_meta_data, action_spec, params={M8!r})",
                "M12_heavy": f"HBDPolicy(building_meta_data, action_spec, params={M12!r})",
                "M16_heavier": f"HBDPolicy(building_meta_data, action_spec, params={M16!r})",
                "B5_fdm_m8": f"FDMTwinPolicy(building_meta_data, action_spec, params={B5_P!r})",
            },
            base_policy="M8_base",
            steps=8640,
            out_name="k11_mass_and_fdm_ab.json",
        )
        p11 = write_kaggle_kernel(KERNELS / "k11_mass_and_fdm_ab", "sb26-k11-mass-and-fdm-ab", "sb26-k11-mass-and-fdm-ab", code_k11)
        print(f"wrote {p11}")

    if "k12" in targets:
        # k12: True deep-winter unused panel (-18.3 to -24.4 C mins, k01e-verified) testing hw_adaptive, mass_w=5.0, cold Bayes, lead_max=4.5
        code_k12 = make_ab_script(
            modules=mods,
            panel_names=["true_winter_4"],
            policies={
                "A3_base": f"HBDPolicy(building_meta_data, action_spec, params={A3!r})",
                "A12_hwadapt": f"HBDPolicy(building_meta_data, action_spec, params={A12!r})",
                "A13_m5_cold": f"HBDPolicy(building_meta_data, action_spec, params={A13!r})",
                "A14_lead45": f"HBDPolicy(building_meta_data, action_spec, params={A14!r})",
            },
            base_policy="A3_base",
            steps=8640,
            out_name="k12_true_winter_ab.json",
        )
        p12 = write_kaggle_kernel(KERNELS / "k12_true_winter_ab", "sb26-k12-true-winter-ab", "sb26-k12-true-winter-ab", code_k12)
        print(f"wrote {p12}")

    if "k14" in targets:
        # k14: Extreme-winter weekend freeze recovery (k12 showed minT=-14.9C, sf=403k K on minneapolis_1!)
        code_k14 = make_ab_script(
            modules=mods,
            panel_names=["true_winter_4"],
            policies={
                "A12_base": f"HBDPolicy(building_meta_data, action_spec, params={A12!r})",
                "A15_lead6": f"HBDPolicy(building_meta_data, action_spec, params={A15!r})",
                "A16_l10_hw348": f"HBDPolicy(building_meta_data, action_spec, params={A16!r})",
                "A17_idle_hold": f"HBDPolicy(building_meta_data, action_spec, params={A17!r})",
            },
            base_policy="A12_base",
            steps=8640,
            out_name="k14_winter_recovery_ab.json",
        )
        p14 = write_kaggle_kernel(KERNELS / "k14_winter_recovery_ab", "sb26-k14-winter-recovery-ab", "sb26-k14-winter-recovery-ab", code_k14)
        print(f"wrote {p14}")

    if "k15" in targets:
        # k15: Pre-heat ramp slope (denver_1 stayed at maxD=5.12K w/ 0.11) + exact PR #3 damper-weighted T_rec
        code_k15 = make_ab_script(
            modules=mods,
            panel_names=["true_winter_4"],
            policies={
                "A15_lead6": f"HBDPolicy(building_meta_data, action_spec, params={A15!r})",
                "A18_lhpk16": f"HBDPolicy(building_meta_data, action_spec, params={A18!r})",
                "A19_lhpk22": f"HBDPolicy(building_meta_data, action_spec, params={A19!r})",
                "A20_exact_rec": f"HBDPolicy(building_meta_data, action_spec, params={A20!r})",
            },
            base_policy="A15_lead6",
            steps=8640,
            out_name="k15_lead_and_recirc_ab.json",
        )
        p15 = write_kaggle_kernel(KERNELS / "k15_lead_and_recirc_ab", "sb26-k15-lead-and-recirc-ab", "sb26-k15-lead-and-recirc-ab", code_k15)
        print(f"wrote {p15}")

    if "k16" in targets:
        # k16: Exact k01d marginal comfort-to-gas pricing (433,031*(K/4)*occ_z/tot_occ) + cold Bayes (mass_w=8.0) + occ_release_cold=4.9
        code_k16 = make_ab_script(
            modules=mods,
            panel_names=["true_winter_4"],
            policies={
                "A15_base": f"HBDPolicy(building_meta_data, action_spec, params={A15!r})",
                "A21_exact_cp": f"HBDPolicy(building_meta_data, action_spec, params={A21!r})",
                "A22_cp_alltemp": f"HBDPolicy(building_meta_data, action_spec, params={A22!r})",
                "A23_cp_rel49": f"HBDPolicy(building_meta_data, action_spec, params={A23!r})",
            },
            base_policy="A15_base",
            steps=8640,
            out_name="k16_exact_reward_ab.json",
        )
        p16 = write_kaggle_kernel(KERNELS / "k16_exact_reward_ab", "sb26-k16-exact-reward-ab", "sb26-k16-exact-reward-ab", code_k16)
        print(f"wrote {p16}")

    for tag, panel, fname in [
        ("k17", "true_winter_4", "k17_cmaes_confirm_winter"),
        ("k18", "confirm_4_k08", "k18_cmaes_confirm_mild"),
    ]:
        if tag in targets:
            slug = f"sb26-{fname.replace('_', '-')}"
            code_c = make_ab_script(
                modules=mods,
                panel_names=[panel],
                policies={
                    "A20_base": f"HBDPolicy(building_meta_data, action_spec, params={A20!r})",
                    "A24_k13_full": f"HBDPolicy(building_meta_data, action_spec, params={A24_K13!r})",
                    "A25_k13_m8": f"HBDPolicy(building_meta_data, action_spec, params={A25_K13_M8!r})",
                    "A26_stack": f"HBDPolicy(building_meta_data, action_spec, params={A26_STACK!r})",
                },
                base_policy="A20_base",
                steps=8640,
                out_name=f"{fname}.json",
            )
            pc = write_kaggle_kernel(KERNELS / fname, slug, slug, code_c)
            print(f"wrote {pc}")

    for tag, panel, fname in [
        ("k20", "true_winter_4", "k20_r2_confirm_winter"),
        ("k21", "confirm_4_k08", "k21_r2_confirm_mild"),
    ]:
        if tag in targets:
            slug = f"sb26-{fname.replace('_', '-')}"
            code_r2 = make_ab_script(
                modules=mods,
                panel_names=[panel],
                policies={
                    "A24_k13_full": f"HBDPolicy(building_meta_data, action_spec, params={A24_K13!r})",
                    "A27_k19_full": f"HBDPolicy(building_meta_data, action_spec, params={A27_K19!r})",
                    "A28_k19_bm06": f"HBDPolicy(building_meta_data, action_spec, params={A28_BM06!r})",
                    "A29_k19_rel49": f"HBDPolicy(building_meta_data, action_spec, params={A29_REL49!r})",
                },
                base_policy="A24_k13_full",
                steps=8640,
                out_name=f"{fname}.json",
            )
            p2 = write_kaggle_kernel(KERNELS / fname, slug, slug, code_r2)
            print(f"wrote {p2}")

    if "k22" in targets:
        # k22: Robustness audit on A24_k13_full (shuffled metadata keys + 0.05 K Gaussian sensor noise)
        code_k22 = make_ab_script(
            modules=mods,
            panel_names=["confirm_4_k08"],
            policies={
                "A24_clean": f"HBDPolicy(building_meta_data, action_spec, params={A24_K13!r})",
            },
            base_policy="A24_clean",
            steps=8640,
            out_name="k22_robustness_audit.json",
            shuffle_meta=True,
            obs_noise_k=0.05,
        )
        p22 = write_kaggle_kernel(KERNELS / "k22_robustness_audit", "sb26-k22-robustness-audit", "sb26-k22-robustness-audit", code_k22)
        print(f"wrote {p22}")

    for tag, panel, fname in [
        ("k23", "true_winter_4", "k23_margin_rel_winter"),
        ("k24", "confirm_4_k08", "k24_margin_rel_mild"),
    ]:
        if tag in targets:
            slug = f"sb26-{fname.replace('_', '-')}"
            code_m = make_ab_script(
                modules=mods,
                panel_names=[panel],
                policies={
                    "A29_base": f"HBDPolicy(building_meta_data, action_spec, params={A29_REL49!r})",
                    "A30_bm01": f"HBDPolicy(building_meta_data, action_spec, params={A30_BM01!r})",
                    "A31_rel80": f"HBDPolicy(building_meta_data, action_spec, params={A31_REL80!r})",
                    "A32_bm00": f"HBDPolicy(building_meta_data, action_spec, params={A32_BM00!r})",
                },
                base_policy="A29_base",
                steps=8640,
                out_name=f"{fname}.json",
            )
            pm = write_kaggle_kernel(KERNELS / fname, slug, slug, code_m)
            print(f"wrote {pm}")

    for tag, panel, fname in [
        ("k25", "true_winter_4", "k25_regime_winter"),
        ("k26", "confirm_4_k08", "k26_regime_mild"),
    ]:
        if tag in targets:
            slug = f"sb26-{fname.replace('_', '-')}"
            code_rg = make_ab_script(
                modules=mods,
                panel_names=[panel],
                policies={
                    "A29_base": f"HBDPolicy(building_meta_data, action_spec, params={A29_REL49!r})",
                    "A33_regime": f"HBDPolicy(building_meta_data, action_spec, params={A33_REG!r})",
                    "A34_reg_bm04": f"HBDPolicy(building_meta_data, action_spec, params={A34_REG_BM04!r})",
                },
                base_policy="A29_base",
                steps=8640,
                out_name=f"{fname}.json",
            )
            prg = write_kaggle_kernel(KERNELS / fname, slug, slug, code_rg)
            print(f"wrote {prg}")


if __name__ == "__main__":
    main()
