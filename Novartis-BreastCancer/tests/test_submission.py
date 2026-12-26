import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validate_submission import validate_submission


class TestSubmissionValidator(unittest.TestCase):
    def test_valid_submission(self):
        te = pd.DataFrame({"USUBJID": [f"id{i}" for i in range(10)]})
        sub = pd.DataFrame({"USUBJID": te["USUBJID"][::-1].values, "prediction": np.linspace(0, 1, 10)})
        stats = validate_submission(sub, te)
        self.assertEqual(stats["n_rows"], 10)

    def test_rejects_nan_dup_bool_and_wrong_ids(self):
        te = pd.DataFrame({"USUBJID": ["a", "b", "c", "d", "e", "f"]})
        with self.assertRaises(ValueError):
            validate_submission(pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": [0, 1, np.nan, 2, 3, 4]}), te)
        with self.assertRaises(ValueError):
            validate_submission(pd.DataFrame({"USUBJID": ["a", "a", "c", "d", "e", "f"], "prediction": [0, 1, 2, 3, 4, 5]}), te)
        with self.assertRaises(ValueError):
            validate_submission(pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": [True, False, True, False, True, False]}), te)
        with self.assertRaises(ValueError):
            validate_submission(pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": np.zeros(6)}), te)


if __name__ == "__main__":
    unittest.main()
