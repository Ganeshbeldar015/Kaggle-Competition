import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import harrell_c_index
from models.aft import PenalizedAFT, _aft_nll_and_grad
from models.cat_surv import CatBoostAFT, CatBoostCox
from models.cox import ElasticNetCoxPH, RidgeCoxPH
from models.lgb_surv import LGBMCox, LGBMDiscreteSurvival, _breslow_grad_hess, _make_groups
from models.nn_surv import DeepSurvMLP, DiscreteHazardMLP
from models.rf_ipcw import ExtraTreesDiscreteSurvival, IPCWLogTimeRidge, SmoothConcordanceLinear
from models.xgb_surv import XGBAFT, XGBCox


class TestSurvivalGradients(unittest.TestCase):
    def test_aft_gradients_finite_diff(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(50, 5))
        log_t = rng.normal(loc=6.0, scale=0.8, size=50)
        e = rng.integers(0, 2, size=50)
        e[:10] = 1
        params = np.concatenate([rng.normal(scale=0.1, size=5), [6.0, 0.0]])
        eps = 1e-6

        for dist in ("weibull", "normal", "logistic"):
            _, grad = _aft_nll_and_grad(params, X, log_t, e, dist=dist, l2=0.25)
            num_grad = np.zeros_like(params)
            for j in range(len(params)):
                pp = params.copy(); pp[j] += eps
                pm = params.copy(); pm[j] -= eps
                fp, _ = _aft_nll_and_grad(pp, X, log_t, e, dist=dist, l2=0.25)
                fm, _ = _aft_nll_and_grad(pm, X, log_t, e, dist=dist, l2=0.25)
                num_grad[j] = (fp - fm) / (2 * eps)
            np.testing.assert_allclose(grad, num_grad, rtol=1e-4, atol=1e-6, err_msg=f"Failed {dist}")

    def test_lgbm_breslow_grad_hess_finite_diff(self):
        rng = np.random.default_rng(9)
        t = rng.integers(1, 10, size=35).astype(float)
        e = rng.integers(0, 2, size=35)
        e[:8] = 1
        order = np.argsort(-t, kind="mergesort")
        td = t[order]
        ed = e[order]
        groups = _make_groups(td, ed)
        preds = rng.normal(scale=0.3, size=35)

        def nll(p):
            eta = p[order]
            shift = float(np.max(eta))
            w = np.exp(eta - shift)
            rcs = np.cumsum(w)
            val = -float(np.dot(ed, eta - shift))
            for _, g_end, m_ev in groups:
                if m_ev > 0:
                    val += m_ev * float(np.log(rcs[g_end - 1]))
            return val

        grad, hess = _breslow_grad_hess(preds, td, ed, order, groups)
        eps = 1e-5
        num_g = np.zeros_like(preds)
        num_h = np.zeros_like(preds)
        f0 = nll(preds)
        for i in range(len(preds)):
            pp = preds.copy(); pp[i] += eps
            pm = preds.copy(); pm[i] -= eps
            fp, fm = nll(pp), nll(pm)
            num_g[i] = (fp - fm) / (2 * eps)
            num_h[i] = (fp - 2 * f0 + fm) / (eps * eps)
        np.testing.assert_allclose(grad, num_g, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(hess, num_h, rtol=1e-3, atol=1e-5)

    def test_all_model_families_ranking_direction(self):
        rng = np.random.default_rng(123)
        n = 180
        X = rng.normal(size=(n, 4))
        # Larger X[:, 0] -> shorter survival time (higher risk); larger X[:, 1] -> longer survival
        log_t = 6.2 - 0.8 * X[:, 0] + 0.6 * X[:, 1] + rng.normal(scale=0.35, size=n)
        t = np.exp(log_t)
        e = np.ones(n, dtype=np.int64)
        e[rng.random(n) < 0.25] = 0
        Xtr, ttr, etr = X[:130], t[:130], e[:130]
        Xva, tva, eva = X[130:], t[130:], e[130:]

        models = {
            "ridge_cox": RidgeCoxPH(l2=0.1),
            "enet_cox": ElasticNetCoxPH(l1=0.02, l2=0.1),
            "ipcw_ridge": IPCWLogTimeRidge(alpha=10.0),
            "et_disc": ExtraTreesDiscreteSurvival(n_bins=6, n_estimators=100, min_samples_leaf=8),
            "smooth_c": SmoothConcordanceLinear(l2=0.1),
            "aft_weibull": PenalizedAFT(dist="weibull", l2=0.1),
            "aft_normal": PenalizedAFT(dist="normal", l2=0.1),
            "aft_logistic": PenalizedAFT(dist="logistic", l2=0.1),
            "lgb_cox": LGBMCox(params={"min_child_samples": 10}, num_boost_round=60),
            "lgb_disc": LGBMDiscreteSurvival(n_bins=6, params={"min_child_samples": 15}, num_boost_round=60),
            "xgb_cox": XGBCox(params={"min_child_weight": 5.0}, num_boost_round=60),
            "xgb_aft": XGBAFT(params={"min_child_weight": 5.0}, num_boost_round=80),
            "cat_cox": CatBoostCox(params={"iterations": 80, "depth": 3}),
            "cat_aft": CatBoostAFT(params={"iterations": 80, "depth": 3}),
            "nn_deepsurv": DeepSurvMLP(hidden=(16,), epochs=50, seeds=(42,)),
            "nn_discrete": DiscreteHazardMLP(n_bins=6, hidden=(16,), epochs=50, seeds=(42,)),
        }
        for name, m in models.items():
            m.fit(Xtr, ttr, etr)
            p = m.predict(Xva)
            self.assertEqual(p.shape, (len(Xva),), msg=name)
            self.assertTrue(np.all(np.isfinite(p)), msg=name)
            c = harrell_c_index(tva, p, eva)
            self.assertGreater(c, 0.72, msg=f"{name} C={c:.3f}")


if __name__ == "__main__":
    unittest.main()
