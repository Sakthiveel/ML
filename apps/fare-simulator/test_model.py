import math
import unittest
from model import loss, simulate, reference_fit, base_derivative, rate_derivative


class TrainingChecks(unittest.TestCase):
    def test_first_update_uses_same_old_pair(self):
        before, after = simulate({"steps": 1})["states"]
        self.assertEqual(before["loss"], 1938.5)
        self.assertEqual(before["base_gradient"], -85.0)
        self.assertEqual(before["rate_gradient"], -435.0)
        self.assertAlmostEqual(after["base"], 20.85)
        self.assertAlmostEqual(after["rate"], 9.35)
        self.assertAlmostEqual(after["loss"], 490.52375)

    def test_converges_to_independent_least_squares_solution(self):
        result = simulate({"steps": 3000})["states"]
        fit = result[-1]
        self.assertAlmostEqual(fit["base"], 40.0, delta=0.001)
        self.assertAlmostEqual(fit["rate"], 10.0, delta=0.001)
        self.assertAlmostEqual(fit["base"] + 6.5 * fit["rate"], 105.0, delta=0.001)
        self.assertTrue(all(b["loss"] <= a["loss"] for a, b in zip(result, result[1:])))

    def test_single_parameter_keeps_base_zero(self):
        states = simulate({"mode": "one", "base": 99, "steps": 100})["states"]
        self.assertTrue(all(s["base"] == 0 for s in states))
        self.assertAlmostEqual(states[-1]["rate"], 17.0588235294)
        self.assertAlmostEqual(states[-1]["loss"], 330.4117647059)

    def test_derivatives_match_independent_finite_differences(self):
        h = 1e-5
        for base, rate in [(20.0, 5.0), (40.0, 10.0), (-10.0, 15.0)]:
            self.assertAlmostEqual(
                base_derivative(base, rate),
                (loss(base + h, rate) - loss(base - h, rate)) / (2 * h),
                places=5,
            )
            self.assertAlmostEqual(
                rate_derivative(base, rate),
                (loss(base, rate + h) - loss(base, rate - h)) / (2 * h),
                places=5,
            )

    def test_bad_learning_rate_stops_without_nonfinite_values(self):
        result = simulate({"learning_rate": 1, "steps": 100})
        self.assertIsNotNone(result["stopped"])
        self.assertLess(len(result["states"]), 101)
        self.assertTrue(all(math.isfinite(s["loss"]) for s in result["states"]))

    def test_invalid_requests(self):
        for request in [
            [],
            {"rate": float("nan")},
            {"learning_rate": 0},
            {"learning_rate": 2},
            {"steps": -1},
            {"steps": True},
            {"mode": "three"},
        ]:
            with self.assertRaises(ValueError):
                simulate(request)

    def test_runs_do_not_share_mutable_state(self):
        simulate({"base": -10, "rate": 30, "steps": 10})
        self.assertEqual(simulate({})["states"][0]["base"], 20.0)

    def test_reference_solution(self):
        self.assertEqual(
            reference_fit("two"), {"base": 40.0, "rate": 10.0, "loss": 1.0}
        )


if __name__ == "__main__":
    unittest.main()
