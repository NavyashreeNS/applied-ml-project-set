"""HTTP layer tests.

Both apps are importable with no model artefacts present — they report the gap
through ``/health`` rather than failing at import — which is what makes these tests
runnable in a clean checkout. Prediction tests skip when a model has not been
trained, and say so, rather than passing vacuously.
"""

from __future__ import annotations

import unittest

from appliedml.common import MODELS_DIR


def _trained(name: str) -> bool:
    return (MODELS_DIR / f"{name}.joblib").exists()


CAR_EXAMPLE = {
    "make": "toyota",
    "fuel_type": "gas",
    "aspiration": "std",
    "num_of_doors": "four",
    "body_style": "sedan",
    "drive_wheels": "fwd",
    "engine_location": "front",
    "engine_type": "ohc",
    "num_of_cylinders": "four",
    "fuel_system": "mpfi",
    "symboling": 1,
    "wheel_base": 95.7,
    "length": 166.3,
    "width": 64.4,
    "height": 53.0,
    "curb_weight": 2094,
    "engine_size": 98,
    "bore": 3.19,
    "stroke": 3.03,
    "compression_ratio": 9.0,
    "horsepower": 70,
    "peak_rpm": 4800,
    "city_mpg": 30,
    "highway_mpg": 37,
}

DISTRICT_EXAMPLE = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.984,
    "AveBedrms": 1.024,
    "Population": 322.0,
    "AveOccup": 2.556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


class TestFlaskCarPrice(unittest.TestCase):
    def setUp(self) -> None:
        from appliedml.serving.flask_app import app

        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_health_reports_a_status(self) -> None:
        response = self.client.get("/health")
        self.assertIn(response.status_code, (200, 503))
        self.assertIn("status", response.get_json())

    def test_rejects_a_missing_body(self) -> None:
        response = self.client.post("/predict")
        self.assertIn(response.status_code, (400, 503))

    def test_rejects_an_empty_batch(self) -> None:
        response = self.client.post("/predict", json={"cars": []})
        self.assertIn(response.status_code, (400, 503))

    @unittest.skipUnless(_trained("carprice"), "carprice model not trained")
    def test_rejects_unknown_fields_by_name(self) -> None:
        # A typo'd field name should be a 400 that names it, not a silent imputation
        # to the dataset median.
        response = self.client.post(
            "/predict", json={**CAR_EXAMPLE, "curbweight": 2094}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("curbweight", str(response.get_json()))

    @unittest.skipUnless(_trained("carprice"), "carprice model not trained")
    def test_predicts_a_plausible_price(self) -> None:
        response = self.client.post("/predict", json=CAR_EXAMPLE)
        self.assertEqual(response.status_code, 200)

        predictions = response.get_json()["predictions"]
        self.assertEqual(len(predictions), 1)
        price = predictions[0]["predicted_price"]
        # The dataset spans 5,118–45,400; a real Corolla-class car belongs near the
        # bottom of that. A prediction outside the training range is a bug.
        self.assertGreater(price, 4_000)
        self.assertLess(price, 20_000)

    @unittest.skipUnless(_trained("carprice"), "carprice model not trained")
    def test_accepts_a_batch(self) -> None:
        response = self.client.post("/predict", json={"cars": [CAR_EXAMPLE, CAR_EXAMPLE]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["predictions"]), 2)

    @unittest.skipUnless(_trained("carprice"), "carprice model not trained")
    def test_warns_when_no_load_bearing_feature_is_supplied(self) -> None:
        # Imputing every important feature yields a number near the dataset median,
        # which is technically valid and practically useless. Say so.
        response = self.client.post("/predict", json={"make": "toyota"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("warnings", response.get_json())

    @unittest.skipUnless(_trained("carprice"), "carprice model not trained")
    def test_model_card_exposes_metrics(self) -> None:
        response = self.client.get("/model")
        self.assertEqual(response.status_code, 200)
        self.assertIn("cv_mae", response.get_json()["metrics"])


class TestFastApiHousingAndSpam(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except ImportError:  # pragma: no cover
            self.skipTest("httpx is required for the FastAPI test client")

        from appliedml.serving.fastapi_app import app

        self.client = TestClient(app)

    def test_health_lists_every_model(self) -> None:
        body = self.client.get("/health").json()
        self.assertIn("housing", body["models"])
        self.assertIn("spam", body["models"])

    def test_unknown_model_card_is_a_404(self) -> None:
        self.assertEqual(self.client.get("/model/nonexistent").status_code, 404)

    def test_rejects_an_out_of_range_field_by_name(self) -> None:
        # Pydantic bounds are the reason FastAPI is used here: a negative income
        # should be a 422 naming MedInc, not a confidently wrong prediction.
        response = self.client.post(
            "/predict/housing", json={"districts": [{**DISTRICT_EXAMPLE, "MedInc": -3}]}
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("MedInc", response.text)

    def test_rejects_an_impossible_latitude(self) -> None:
        response = self.client.post(
            "/predict/housing", json={"districts": [{**DISTRICT_EXAMPLE, "Latitude": 80}]}
        )
        self.assertEqual(response.status_code, 422)

    def test_rejects_a_missing_field(self) -> None:
        incomplete = {k: v for k, v in DISTRICT_EXAMPLE.items() if k != "MedInc"}
        response = self.client.post("/predict/housing", json={"districts": [incomplete]})
        self.assertEqual(response.status_code, 422)

    def test_rejects_an_empty_district_list(self) -> None:
        self.assertEqual(
            self.client.post("/predict/housing", json={"districts": []}).status_code, 422
        )

    @unittest.skipUnless(_trained("housing"), "housing model not trained")
    def test_predicts_a_plausible_house_value(self) -> None:
        response = self.client.post("/predict/housing", json={"districts": [DISTRICT_EXAMPLE]})
        self.assertEqual(response.status_code, 200)

        body = response.json()
        value = body["predictions"][0]["predicted_value_100k"]
        self.assertGreater(value, 0.1)
        self.assertLessEqual(value, 5.1)  # target is censored at 5.00001

        # The two fields must describe the same prediction. They agree to within the
        # rounding applied to each: 4 decimal places on the 100k figure is $10, and
        # the dollar figure is rounded to whole dollars.
        usd = body["predictions"][0]["predicted_value_usd"]
        self.assertAlmostEqual(usd, value * 100_000, delta=10.0)

    @unittest.skipUnless(_trained("housing"), "housing model not trained")
    def test_every_housing_response_carries_the_evaluation_caveat(self) -> None:
        # The random-split figure alone overstates what this model can do, so the
        # blocked-split result ships with every prediction rather than only in the
        # README.
        body = self.client.post(
            "/predict/housing", json={"districts": [DISTRICT_EXAMPLE]}
        ).json()
        caveat = body["evaluation_caveat"]
        self.assertIn("random_split_r2", caveat)
        self.assertIn("geographically_blocked_r2", caveat)
        self.assertLess(caveat["geographically_blocked_r2"], caveat["random_split_r2"])

    @unittest.skipUnless(_trained("spam"), "spam model not trained")
    def test_classifies_obvious_spam_and_obvious_ham(self) -> None:
        response = self.client.post(
            "/predict/spam",
            json={
                "messages": [
                    "WINNER!! You have been selected to receive a FREE prize. "
                    "Call 09061701461 now to claim. Txt STOP to opt out.",
                    "Hey, are we still meeting at 6 for dinner?",
                ]
            },
        )
        self.assertEqual(response.status_code, 200)

        predictions = response.json()["predictions"]
        self.assertTrue(predictions[0]["is_spam"])
        self.assertFalse(predictions[1]["is_spam"])
        self.assertGreater(
            predictions[0]["spam_probability"], predictions[1]["spam_probability"]
        )

    @unittest.skipUnless(_trained("spam"), "spam model not trained")
    def test_spam_response_explains_its_operating_point(self) -> None:
        body = self.client.post(
            "/predict/spam", json={"messages": ["hello there"]}
        ).json()
        self.assertIn("threshold", body["operating_point"])
        self.assertIn("precision_spam", body["operating_point"])

    def test_rejects_a_batch_of_only_empty_messages(self) -> None:
        response = self.client.post("/predict/spam", json={"messages": ["", "   "]})
        self.assertIn(response.status_code, (400, 503))


if __name__ == "__main__":
    unittest.main()
