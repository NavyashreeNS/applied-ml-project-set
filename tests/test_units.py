"""Unit tests for the pieces that do not need a trained model or a network call.

These cover the logic where being wrong is silent: a threshold chosen by the wrong
rule, a log transform applied in one direction only, a geographic split that isn't
actually geographic. All of those produce a plausible number rather than an error.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from appliedml.common import ModelCard, load_model, save_model


class TestModelCard(unittest.TestCase):
    def _card(self, **overrides) -> ModelCard:
        defaults = dict(
            name="unit",
            task="regression",
            dataset="synthetic",
            n_samples=10,
            n_features=3,
            algorithm="mean",
            metrics={"mae": 1.5},
        )
        defaults.update(overrides)
        return ModelCard(**defaults)  # type: ignore[arg-type]

    def test_fills_in_provenance_automatically(self) -> None:
        # A bare artefact with no record of how it was made is not deployable, so
        # these fields are populated whether the caller remembers or not.
        card = self._card()
        self.assertTrue(card.trained_at)
        self.assertTrue(card.python_version)
        self.assertTrue(card.sklearn_version)

    def test_respects_explicit_provenance(self) -> None:
        card = self._card(trained_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(card.trained_at, "2026-01-01T00:00:00+00:00")

    def test_serialises_to_json(self) -> None:
        # The card is written as JSON, so a non-serialisable value would only fail
        # at save time — check it here instead.
        payload = json.dumps(self._card().to_dict())
        self.assertIn("mae", payload)


class TestPersistence(unittest.TestCase):
    def test_round_trips_a_model_and_its_card(self) -> None:
        from sklearn.linear_model import LinearRegression

        model = LinearRegression().fit([[0.0], [1.0], [2.0]], [0.0, 2.0, 4.0])
        card = ModelCard(
            name="roundtrip",
            task="regression",
            dataset="synthetic",
            n_samples=3,
            n_features=1,
            algorithm="LinearRegression",
            metrics={"r2": 1.0},
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            model_path, card_path = save_model(model, card, path)
            self.assertTrue(model_path.exists())
            self.assertTrue(card_path.exists())

            loaded, loaded_card = load_model("roundtrip", path)
            self.assertAlmostEqual(float(loaded.predict([[3.0]])[0]), 6.0, places=6)
            self.assertEqual(loaded_card["metrics"]["r2"], 1.0)

    def test_missing_model_names_the_training_command(self) -> None:
        # "Model missing" almost always means "not trained yet", so the fix belongs
        # in the error message.
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError) as context:
                load_model("absent", Path(directory))
            self.assertIn("train", str(context.exception))


class TestSpamThreshold(unittest.TestCase):
    def test_picks_the_lowest_threshold_meeting_the_precision_floor(self) -> None:
        from appliedml.spam import threshold_for_precision

        # Perfectly separable: every spam scores above every ham, so a low threshold
        # already gives perfect precision and the most recall.
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.01, 0.02, 0.03, 0.04, 0.90, 0.92, 0.95, 0.99])

        threshold, precision, recall = threshold_for_precision(scores, labels, 0.99)
        self.assertLessEqual(threshold, 0.90)
        self.assertAlmostEqual(precision, 1.0, places=6)
        self.assertAlmostEqual(recall, 1.0, places=6)

    def test_falls_back_to_a_half_when_the_floor_is_unreachable(self) -> None:
        from appliedml.spam import threshold_for_precision

        # Scores carry no signal, so no threshold reaches 99% precision. Returning a
        # threshold that filters nothing would be worse than saying so.
        labels = np.array([0, 1, 0, 1, 0, 1])
        scores = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

        threshold, precision, _ = threshold_for_precision(scores, labels, 0.99)
        self.assertEqual(threshold, 0.5)
        self.assertTrue(np.isnan(precision))

    def test_a_higher_floor_never_lowers_the_threshold(self) -> None:
        from appliedml.spam import threshold_for_precision

        labels = np.array([0, 0, 0, 1, 1, 1, 0, 1])
        scores = np.array([0.1, 0.2, 0.6, 0.55, 0.7, 0.9, 0.4, 0.8])

        lenient, _, _ = threshold_for_precision(scores, labels, 0.5)
        strict, _, _ = threshold_for_precision(scores, labels, 1.0)
        self.assertGreaterEqual(strict, lenient)


class TestLogTargetRegressor(unittest.TestCase):
    def test_fits_in_log_space_and_predicts_in_currency_space(self) -> None:
        from sklearn.linear_model import LinearRegression

        from appliedml.carprice import LogTargetRegressor

        # log(price) is exactly linear in x here, so a perfect fit in log space must
        # reproduce the original prices — which only happens if the inverse
        # transform is applied. Forgetting it would return ~9.2 instead of ~10,000.
        features = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
        prices = pd.Series(np.exp([9.0, 9.5, 10.0, 10.5]))

        model = LogTargetRegressor(LinearRegression()).fit(features, prices)
        predictions = model.predict(features)

        np.testing.assert_allclose(predictions, prices.to_numpy(), rtol=1e-6)
        self.assertGreater(predictions[0], 1_000)

    def test_refuses_non_positive_prices(self) -> None:
        from sklearn.linear_model import LinearRegression

        from appliedml.carprice import LogTargetRegressor

        features = pd.DataFrame({"x": [0.0, 1.0]})
        with self.assertRaises(ValueError):
            LogTargetRegressor(LinearRegression()).fit(features, pd.Series([0.0, 5.0]))

    def test_is_clonable_as_a_scikit_learn_estimator(self) -> None:
        # cross_val_predict clones the estimator, so a class that isn't a proper
        # estimator fails only once you try to cross-validate it.
        from sklearn.base import clone, is_regressor
        from sklearn.linear_model import LinearRegression

        from appliedml.carprice import LogTargetRegressor

        model = LogTargetRegressor(LinearRegression())
        self.assertTrue(is_regressor(model))
        self.assertIsInstance(clone(model), LogTargetRegressor)


class TestHousingFeatures(unittest.TestCase):
    def test_derives_the_three_ratios(self) -> None:
        from appliedml.housing import add_ratio_features

        frame = pd.DataFrame(
            {
                "AveRooms": [6.0],
                "AveBedrms": [1.5],
                "Population": [300.0],
                "AveOccup": [3.0],
            }
        )
        result = add_ratio_features(frame)

        self.assertAlmostEqual(float(result["bedroom_ratio"].iloc[0]), 0.25)
        self.assertAlmostEqual(float(result["households"].iloc[0]), 100.0)
        self.assertAlmostEqual(float(result["rooms_per_person"].iloc[0]), 2.0)

    def test_does_not_mutate_its_input(self) -> None:
        from appliedml.housing import add_ratio_features

        frame = pd.DataFrame({"AveRooms": [6.0], "AveBedrms": [1.5]})
        add_ratio_features(frame)
        self.assertNotIn("bedroom_ratio", frame.columns)

    def test_zero_denominators_do_not_become_zero_ratios(self) -> None:
        # A ratio over zero is undefined, not zero. Filling with the median keeps the
        # row usable without asserting something false about it.
        from appliedml.housing import add_ratio_features

        frame = pd.DataFrame(
            {
                "AveRooms": [6.0, 0.0],
                "AveBedrms": [1.5, 1.0],
                "Population": [300.0, 200.0],
                "AveOccup": [3.0, 0.0],
            }
        )
        result = add_ratio_features(frame)
        self.assertFalse(result.isna().to_numpy().any())
        self.assertNotEqual(float(result["bedroom_ratio"].iloc[1]), 0.0)

    def test_is_importable_at_module_level_so_the_pipeline_pickles(self) -> None:
        # A lambda here would make joblib.dump fail — discovered at deployment time
        # rather than training time, which is the worst moment to find out.
        import pickle

        from appliedml.housing import add_ratio_features

        self.assertTrue(pickle.dumps(add_ratio_features))

    def test_blocked_split_separates_by_latitude(self) -> None:
        from appliedml.housing import blocked_split

        features = pd.DataFrame({"Latitude": [33.0, 34.0, 35.0, 36.0, 41.0]})
        target = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

        train_x, test_x, train_y, test_y, boundary = blocked_split(features, target, 0.8)

        # No overlap, and every test latitude is north of every training latitude.
        self.assertGreater(len(train_x), 0)
        self.assertGreater(len(test_x), 0)
        self.assertGreater(test_x["Latitude"].min(), train_x["Latitude"].max())
        self.assertEqual(len(train_y) + len(test_y), len(target))
        self.assertGreaterEqual(boundary, float(train_x["Latitude"].max()))


class TestPipelinesBuild(unittest.TestCase):
    """The pipelines must be constructible without touching data or the network."""

    def test_spam_pipeline_builds(self) -> None:
        from appliedml.spam import build_pipeline

        pipeline = build_pipeline()
        self.assertIn("features", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)

    def test_spam_uses_both_word_and_character_features(self) -> None:
        # Character n-grams are what catch deliberate obfuscation like "W1N" and
        # "c@ll"; losing them would quietly cost recall.
        from appliedml.spam import build_pipeline

        union = build_pipeline().named_steps["features"]
        analysers = {name: step.analyzer for name, step in union.transformer_list}
        self.assertEqual(analysers["words"], "word")
        self.assertEqual(analysers["chars"], "char_wb")

    def test_carprice_pipeline_builds_with_declared_columns(self) -> None:
        from appliedml.carprice import CATEGORICAL, build_pipeline

        pipeline = build_pipeline(["engine_size", "curb_weight"])
        transformers = dict(
            (name, columns)
            for name, _, columns in pipeline.named_steps["prepare"].transformers
        )
        self.assertEqual(transformers["categorical"], CATEGORICAL)

    def test_housing_pipeline_has_no_pointless_scaler(self) -> None:
        # Trees do not need feature scaling. Including a StandardScaler would be
        # cargo-culting, so its absence is deliberate and worth pinning.
        from appliedml.housing import build_pipeline

        self.assertNotIn("scale", build_pipeline().named_steps)


if __name__ == "__main__":
    unittest.main()
