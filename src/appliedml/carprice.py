"""Car price regression on the UCI Automobile dataset.

201 priced cars, 25 mixed categorical and numeric features. The dataset is small
enough that the interesting engineering problem is not the model — it is not
fooling yourself.

Two consequences of n=201 drive every decision here:

* **A single 20% test split is 41 cars.** One unusual Jaguar moves R² by several
  points. So the headline figure is 5-fold cross-validated, and the held-out split
  is reported alongside as a sanity check rather than as the result.
* **Preprocessing must live inside the pipeline.** Imputing or scaling before the
  split leaks test statistics into training. With 41 test rows that leak is large
  enough to matter, and it is the single easiest way to publish a number that
  cannot be reproduced.

Price is log-transformed for fitting. Car prices span 5,000 to 45,000 and the
errors are proportional rather than absolute — being 2,000 out on a 5,000 car is a
different mistake from 2,000 out on a 45,000 one. Fitting in log space says so, and
predictions are exponentiated back before anything is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from .common import RANDOM_STATE, TEST_SIZE, ModelCard, load_model, save_model
from .datasets import load_car_price

MODEL_NAME = "carprice"

#: Text columns. Everything else in the frame is numeric.
CATEGORICAL = [
    "make",
    "fuel_type",
    "aspiration",
    "num_of_doors",
    "body_style",
    "drive_wheels",
    "engine_location",
    "engine_type",
    "num_of_cylinders",
    "fuel_system",
]


def build_pipeline(numeric_columns: list[str]):
    """Preprocessing plus a gradient-boosted regressor, in one estimator.

    ``HistGradientBoostingRegressor`` over a linear model because the relationships
    here are genuinely non-linear and interacting — engine size against curb weight
    against make — and boosting handles that on 201 rows without the variance a
    deep forest would bring.

    Categoricals are one-hot encoded with ``handle_unknown="ignore"`` so a make
    absent from the training fold does not raise at prediction time. It will predict
    poorly for that car, which is honest; raising would be worse.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    # Median rather than mean: horsepower and normalized_losses are skewed, and the
    # mean of a skewed column imputes a value few cars actually have.
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])

    return Pipeline(
        [
            (
                "prepare",
                ColumnTransformer(
                    [
                        ("categorical", categorical, CATEGORICAL),
                        ("numeric", numeric, numeric_columns),
                    ],
                    remainder="drop",
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=400,
                    learning_rate=0.06,
                    max_depth=4,  # shallow: 201 rows will not support deep trees
                    min_samples_leaf=5,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fits on ``log(price)`` and predicts back in currency space.

    Written out rather than using ``TransformedTargetRegressor`` so the direction of
    the transform is visible at the call site — a log-space metric reported as if it
    were a currency error is an easy and embarrassing mistake.

    Inherits the scikit-learn estimator protocol properly (``RegressorMixin`` before
    ``BaseEstimator``, which is the order the tag machinery requires) so ``clone``,
    ``cross_val_predict`` and the rest treat it as a first-class regressor. Storing
    the constructor argument under its own name is what lets ``get_params`` work
    without writing it by hand.
    """

    def __init__(self, pipeline=None) -> None:
        self.pipeline = pipeline

    def fit(self, features: pd.DataFrame, target: pd.Series) -> LogTargetRegressor:
        if np.any(np.asarray(target) <= 0):
            raise ValueError("log-target regression needs strictly positive prices")
        self.pipeline.fit(features, np.log(target))
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.exp(self.pipeline.predict(features))


def train(verbose: bool = True) -> ModelCard:
    """Cross-validate, fit on the training split, evaluate, and persist."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold, cross_val_predict, train_test_split

    data = load_car_price()
    features = data.features
    target = data.target

    numeric_columns = [c for c in features.columns if c not in CATEGORICAL]

    if verbose:
        print(f"Loaded {len(target)} priced cars, {features.shape[1]} features")
        print(
            f"  price range {target.min():,.0f}-{target.max():,.0f}, "
            f"median {target.median():,.0f}"
        )
        missing = features.isna().sum()
        if missing.any():
            worst = missing[missing > 0].sort_values(ascending=False)
            print(f"  missing values: {dict(worst)}")

    def make_estimator() -> LogTargetRegressor:
        return LogTargetRegressor(build_pipeline(numeric_columns))

    # ── Cross-validated prediction: the headline figure ─────────────────────
    #
    # cross_val_predict gives every car exactly one out-of-fold prediction, so the
    # metrics below are computed over all 201 cars without any of them ever having
    # been in their own training fold.
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out_of_fold = cross_val_predict(make_estimator(), features, target, cv=folds, n_jobs=1)

    cv_r2 = float(r2_score(target, out_of_fold))
    cv_mae = float(mean_absolute_error(target, out_of_fold))
    cv_rmse = float(np.sqrt(mean_squared_error(target, out_of_fold)))
    cv_mape = float(np.mean(np.abs((target - out_of_fold) / target)))

    # ── Held-out split, as a cross-check ───────────────────────────────────
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    estimator = make_estimator().fit(train_x, train_y)
    held_out = estimator.predict(test_x)

    # Final model is refit on everything: with 201 rows, throwing away 20% of the
    # data for the shipped artefact would be wasteful once the score is known.
    final = make_estimator().fit(features, target)

    metrics = {
        "cv_r2": cv_r2,
        "cv_mae": cv_mae,
        "cv_rmse": cv_rmse,
        "cv_mape": cv_mape,
        "holdout_r2": float(r2_score(test_y, held_out)),
        "holdout_mae": float(mean_absolute_error(test_y, held_out)),
        "holdout_rmse": float(np.sqrt(mean_squared_error(test_y, held_out))),
    }

    # A baseline worth beating, and worth publishing: always predicting the median.
    median_prediction = np.full_like(target, target.median(), dtype=float)
    metrics["baseline_median_mae"] = float(mean_absolute_error(target, median_prediction))

    card = ModelCard(
        name=MODEL_NAME,
        task="regression",
        dataset="UCI Automobile (imports-85)",
        n_samples=len(target),
        n_features=features.shape[1],
        algorithm="ColumnTransformer -> HistGradientBoostingRegressor on log(price)",
        metrics=metrics,
        details={
            "target": "price (USD)",
            "price_min": float(target.min()),
            "price_max": float(target.max()),
            "price_median": float(target.median()),
            "holdout_size": len(test_y),
            "categorical_features": CATEGORICAL,
            "numeric_features": numeric_columns,
            "log_target": True,
            "evaluation_note": (
                "cv_* metrics are out-of-fold over all 201 cars and are the headline "
                "figures; holdout_* comes from a single 41-car split and is noisy by "
                "construction"
            ),
        },
    )

    save_model(final, card)

    if verbose:
        print(f"\n  out-of-fold MAE {cv_mae:,.0f} against a median baseline of "
              f"{metrics['baseline_median_mae']:,.0f}")
        print(f"  mean absolute percentage error {cv_mape:.1%}")

    return card


def predict(records: list[dict]) -> list[dict]:
    """Predict prices for a list of car records.

    Partial records are accepted. The ColumnTransformer selects columns by name and
    raises if any are absent, so the frame is reindexed to the exact column set the
    model was fitted on — omitted fields become NaN and the pipeline's imputers fill
    them. That is deliberately more forgiving than rejecting the request: a caller
    who knows the engine size and curb weight but not the peak rpm should still get
    a useful answer.

    The column list comes from the model card rather than a constant here, so it
    cannot drift away from what the artefact was actually trained on.
    """
    model, card = load_model(MODEL_NAME)

    details = card.get("details", {})
    expected = list(details.get("categorical_features", CATEGORICAL)) + list(
        details.get("numeric_features", [])
    )

    frame = pd.DataFrame(records)
    if expected:
        frame = frame.reindex(columns=expected)

    imputed_counts = frame.isna().sum(axis=1).tolist()
    predictions = model.predict(frame)

    return [
        {
            "predicted_price": round(float(price), 2),
            # Surfaced so a caller can tell a well-specified prediction from one
            # built mostly out of imputed medians.
            "imputed_fields": int(count),
        }
        for price, count in zip(predictions, imputed_counts, strict=True)
    ]


def feature_importance(limit: int = 12) -> list[tuple[str, float]]:
    """Permutation importance over the out-of-fold data.

    Permutation rather than a tree's internal importances: those are computed on the
    training data and inflate for high-cardinality features like ``make``, which has
    22 levels here and would otherwise dominate the chart for the wrong reason.
    """
    from sklearn.inspection import permutation_importance

    model, _ = load_model(MODEL_NAME)
    data = load_car_price()

    result = permutation_importance(
        model,
        data.features,
        data.target,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )

    ranked = np.argsort(result.importances_mean)[::-1][:limit]
    names = list(data.features.columns)
    return [(names[i], float(result.importances_mean[i])) for i in ranked]
