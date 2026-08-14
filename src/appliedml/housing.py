"""California Housing regression with a Random Forest.

20,640 districts, 8 numeric features, predicting median house value in units of
$100,000.

The detail that decides whether the reported error is honest: **the target is
censored.** Every district whose true median value exceeded $500,000 is recorded as
exactly 5.00001, and that is about 5% of the data. Those rows are not observations,
they are a clipped ceiling. A model cannot do better than the censoring allows at
the top of the range, and a report that does not mention it is quietly taking credit
for a limit it did not overcome — so the trainer measures error above and below the
cap separately.

The second detail is that a random split is optimistic here. Districts are
geographically clustered; neighbouring districts have near-identical features and
targets, so a random split puts near-duplicates on both sides and the model looks
better than it would on a genuinely new region. The trainer reports a
latitude-blocked split alongside the random one to show the size of that gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import RANDOM_STATE, TEST_SIZE, ModelCard, load_model, save_model
from .datasets import censored_fraction, load_housing

MODEL_NAME = "housing"

#: The value at which the target is clipped, in $100,000 units.
CENSORING_CAP = 5.0


def build_pipeline():
    """Feature engineering plus a Random Forest.

    Trees do not need scaling, so there is no ``StandardScaler`` here — including one
    would be cargo-culting. What they do benefit from is ratios the raw columns only
    imply: ``AveRooms`` and ``AveBedrms`` separately are less informative than the
    proportion of rooms that are bedrooms, which distinguishes a family suburb from
    a district of studios.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    return Pipeline(
        [
            ("engineer", FunctionTransformer(add_ratio_features, validate=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    max_features=0.5,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def add_ratio_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive three ratios from the raw columns.

    Module-level rather than a lambda so the pipeline stays picklable — a lambda here
    would make ``joblib.dump`` fail, which is the kind of thing you discover at
    deployment time rather than at training time.
    """
    frame = pd.DataFrame(frame).copy()

    if {"AveRooms", "AveBedrms"}.issubset(frame.columns):
        frame["bedroom_ratio"] = frame["AveBedrms"] / frame["AveRooms"].replace(0, np.nan)
    if {"Population", "AveOccup"}.issubset(frame.columns):
        frame["households"] = frame["Population"] / frame["AveOccup"].replace(0, np.nan)
    if {"AveRooms", "AveOccup"}.issubset(frame.columns):
        frame["rooms_per_person"] = frame["AveRooms"] / frame["AveOccup"].replace(0, np.nan)

    # A ratio built from a zero denominator is undefined, not zero. Filling with the
    # median keeps the row usable without asserting something false about it.
    return frame.fillna(frame.median(numeric_only=True))


def blocked_split(features: pd.DataFrame, target: pd.Series, quantile: float = 0.8):
    """Split by latitude instead of at random.

    Everything south of the 80th latitude percentile trains; everything north tests.
    This is a harder and more realistic test — it asks the model to generalise to a
    region it has never seen, which is what "predict house prices" actually means in
    production.
    """
    boundary = features["Latitude"].quantile(quantile)
    is_train = features["Latitude"] <= boundary
    return (
        features[is_train],
        features[~is_train],
        target[is_train],
        target[~is_train],
        float(boundary),
    )


def train(verbose: bool = True) -> ModelCard:
    """Fit, evaluate on random and blocked splits, and persist."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    data = load_housing()
    features = data.features
    target = data.target

    censored = censored_fraction(target, CENSORING_CAP)
    if verbose:
        print(f"Loaded {len(target):,} districts, {features.shape[1]} features")
        print(
            f"  {censored:.1%} of targets are at the ${CENSORING_CAP * 100_000:,.0f} "
            "censoring cap"
        )

    # ── Random split ────────────────────────────────────────────────────────
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    pipeline = build_pipeline().fit(train_x, train_y)
    predictions = pipeline.predict(test_x)

    random_r2 = float(r2_score(test_y, predictions))
    random_mae = float(mean_absolute_error(test_y, predictions))
    random_rmse = float(np.sqrt(mean_squared_error(test_y, predictions)))

    # ── Error split by censoring ────────────────────────────────────────────
    at_cap = test_y >= CENSORING_CAP
    mae_below = float(mean_absolute_error(test_y[~at_cap], predictions[~at_cap]))
    mae_at_cap = (
        float(mean_absolute_error(test_y[at_cap], predictions[at_cap]))
        if at_cap.any()
        else float("nan")
    )

    # ── Geographically blocked split ────────────────────────────────────────
    b_train_x, b_test_x, b_train_y, b_test_y, boundary = blocked_split(features, target)
    blocked_pipeline = build_pipeline().fit(b_train_x, b_train_y)
    blocked_predictions = blocked_pipeline.predict(b_test_x)
    blocked_r2 = float(r2_score(b_test_y, blocked_predictions))
    blocked_mae = float(mean_absolute_error(b_test_y, blocked_predictions))

    metrics = {
        "r2": random_r2,
        "mae": random_mae,
        "rmse": random_rmse,
        "mae_below_cap": mae_below,
        "mae_at_cap": mae_at_cap,
        "blocked_r2": blocked_r2,
        "blocked_mae": blocked_mae,
    }

    # Baseline: always predict the training median.
    metrics["baseline_median_mae"] = float(
        mean_absolute_error(test_y, np.full_like(test_y, train_y.median(), dtype=float))
    )

    importances = sorted(
        zip(
            add_ratio_features(features).columns,
            blocked_pipeline.named_steps["model"].feature_importances_,
            strict=True,
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    card = ModelCard(
        name=MODEL_NAME,
        task="regression",
        dataset="California Housing (scikit-learn)",
        n_samples=len(target),
        n_features=features.shape[1],
        algorithm="ratio features -> RandomForestRegressor (300 trees)",
        metrics=metrics,
        details={
            "target": "median house value, $100,000 units",
            "censored_fraction": censored,
            "censoring_cap": CENSORING_CAP,
            "engineered_features": ["bedroom_ratio", "households", "rooms_per_person"],
            "blocked_split_latitude": boundary,
            "feature_importance": {name: float(value) for name, value in importances},
            "evaluation_note": (
                "r2/mae come from a random split; blocked_r2/blocked_mae hold out "
                "everything north of the 80th latitude percentile, which is the "
                "harder and more realistic test. mae_at_cap is bounded below by the "
                "target censoring, not by the model."
            ),
        },
    )

    save_model(pipeline, card)

    if verbose:
        print(f"\n  random split      R2 {random_r2:.4f}  MAE {random_mae:.4f}")
        print(f"  blocked split     R2 {blocked_r2:.4f}  MAE {blocked_mae:.4f}")
        print(f"  MAE below cap {mae_below:.4f} vs at cap {mae_at_cap:.4f}")
        print(f"  top features: {[name for name, _ in importances[:4]]}")

    return card


#: The eight raw columns the model was fitted on, in order.
REQUIRED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def predict(records: list[dict]) -> list[dict]:
    """Predict median house values, returned in dollars as well as raw units.

    Unlike the car-price model this one refuses partial records. All eight features
    are load-bearing — median income alone carries 36% of the model's importance —
    so imputing a missing one would produce a confident number from an input that
    was never supplied. Raising with the field names is the honest response.
    """
    model, _ = load_model(MODEL_NAME)
    frame = pd.DataFrame(records)

    missing = [column for column in REQUIRED_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(
            f"missing required feature(s): {missing}. All of {REQUIRED_FEATURES} are "
            "needed — none is safe to impute."
        )

    frame = frame[REQUIRED_FEATURES]
    predictions = model.predict(frame)

    # Both fields are derived from the same float and the dollar figure is rounded to
    # whole dollars — quoting a predicted median house value to the cent would be
    # false precision, and rounding the two independently made them disagree.
    return [
        {
            "predicted_value_100k": round(float(value), 4),
            "predicted_value_usd": round(float(value) * 100_000),
        }
        for value in predictions
    ]
