import unittest
import pandas as pd
from booking import prepare, TARGET
from lounge import forecast, TIERS
from run import synthetic


class AnalysisTests(unittest.TestCase):
    def test_profiles_stay_together(self):
        a, _ = synthetic()
        row = a.iloc[[0]].copy()
        row[TARGET] = 1 - row[TARGET]
        x, _, groups = prepare(pd.concat([a, a.iloc[[0]], row]))
        self.assertEqual(len(x), len(a) + 1)
        self.assertEqual(groups.iloc[0], groups.iloc[-1])
        self.assertNotIn(TARGET, x)
        self.assertTrue((x.airport_a + x.airport_b == x.route).all())

    def test_capacity_weighting(self):
        _, f = synthetic()
        f = f.iloc[[0, 8, 48]].copy()
        f["ECONOMY_SEATS"] = [80, 280, 180]
        f[TIERS[0]] = [10, 15, 99]
        self.assertAlmostEqual(forecast(f)["estimated"][TIERS[0]], 12.5)

    def test_unknown_group(self):
        _, f = synthetic()
        f.loc[48, "HAUL"] = "NEW"
        with self.assertRaisesRegex(ValueError, "Unseen"):
            forecast(f)
