"""Smoke tests for the Flask app and the trained model. Run: python -m unittest -v"""
import unittest

import pandas as pd

from app import app, model

VALID = {
    "longitude": "-118.49", "latitude": "34.26", "housing_median_age": "29",
    "total_rooms": "2127", "total_bedrooms": "435", "population": "1166",
    "households": "409", "median_income": "3.5", "ocean_proximity": "NEAR OCEAN",
}


def predict(**overrides):
    row = dict(VALID)
    row.update(overrides)
    row = {k: float(v) if k != "ocean_proximity" else v for k, v in row.items()}
    return float(model.predict(pd.DataFrame([row]))[0])


class ModelTests(unittest.TestCase):
    def test_model_loads(self):
        self.assertTrue(hasattr(model, "predict"))

    def test_prediction_is_positive_and_plausible(self):
        p = predict()
        self.assertGreater(p, 0)
        self.assertLess(p, 1_000_000)  # target is capped at $500k

    def test_prediction_increases_with_income(self):
        self.assertGreater(predict(median_income="8"), predict(median_income="2"))

    def test_ocean_proximity_effect(self):
        self.assertGreater(predict(ocean_proximity="NEAR BAY"), predict(ocean_proximity="INLAND"))

    def test_missing_value_row_does_not_crash(self):
        # total_bedrooms is NaN for 207 districts; the imputer must handle it
        p = predict(total_bedrooms="nan")
        self.assertGreater(p, 0)


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_get_renders_form(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"House Value Estimator", r.data)
        self.assertIn(b"ocean_proximity", r.data)

    def test_valid_post_returns_estimate(self):
        r = self.client.post("/", data=VALID)
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Estimate: $", r.data)

    def test_out_of_range_input_shows_error(self):
        r = self.client.post("/", data={**VALID, "median_income": "99"})
        self.assertIn(b"must be between", r.data)
        self.assertNotIn(b"Estimate: $", r.data)

    def test_bad_ocean_proximity_shows_error(self):
        r = self.client.post("/", data={**VALID, "ocean_proximity": "MARS"})
        self.assertIn(b"Unknown ocean proximity", r.data)

    def test_missing_field_shows_error(self):
        incomplete = {k: v for k, v in VALID.items() if k != "latitude"}
        r = self.client.post("/", data=incomplete)
        self.assertIn(b"Check your input", r.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
