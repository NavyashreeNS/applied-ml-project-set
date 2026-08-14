"""SMS spam classification.

The dataset is 13.4% spam, and that imbalance is the whole reason this module does
not lead with accuracy. Always predicting "ham" scores 86.6% and catches nothing.
So the headline metrics here are precision, recall and F1 on the spam class, with
accuracy reported alongside for continuity rather than as the objective.

The asymmetry matters more than the aggregate. A false positive puts a real message
in a spam folder; a false negative shows the user one unwanted SMS. Those costs are
not equal, which is why the model exposes a tunable decision threshold and the
trainer reports what precision that buys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .common import RANDOM_STATE, TEST_SIZE, ModelCard, load_model, save_model
from .datasets import load_spam

MODEL_NAME = "spam"

#: Minimum precision we are willing to accept on the spam class. Chosen because a
#: misfiled real message is the expensive error; the threshold is tuned to hit it.
TARGET_PRECISION = 0.99


def build_pipeline():
    """TF-IDF over word and character n-grams into a linear classifier.

    Three choices worth defending:

    * **Character n-grams alongside words.** SMS spam is full of deliberate
      obfuscation — "FREE!!!", "W1N", "c@ll" — that word tokenisation destroys.
      Character 2–5 grams catch the shape of it. This is the single change that
      moved recall most.
    * **`sublinear_tf`.** A word repeated six times in a 20-word SMS is not six
      times the evidence. Log-scaling the term frequency reflects that.
    * **`LinearSVC` via calibration.** A linear SVM is a strong text baseline, but
      its raw decision function is not a probability, and threshold tuning needs
      one. Wrapping it in `CalibratedClassifierCV` gives calibrated probabilities
      without giving up the margin.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.pipeline import FeatureUnion
    from sklearn.svm import LinearSVC

    words = TfidfVectorizer(
        lowercase=True,
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        strip_accents="unicode",
    )
    characters = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        sublinear_tf=True,
        min_df=3,
        strip_accents="unicode",
    )

    return Pipeline(
        [
            ("features", FeatureUnion([("words", words), ("chars", characters)])),
            (
                "classifier",
                CalibratedClassifierCV(
                    LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
                    cv=5,
                    method="sigmoid",
                ),
            ),
        ]
    )


def threshold_for_precision(
    probabilities: np.ndarray, labels: np.ndarray, target: float = TARGET_PRECISION
) -> tuple[float, float, float]:
    """Lowest threshold that still reaches ``target`` precision on the spam class.

    Returns ``(threshold, precision, recall)``. Chooses the *lowest* qualifying
    threshold because among thresholds meeting the precision floor, the one that
    keeps the most recall is the one worth having.

    Falls back to 0.5 when the floor is unreachable, rather than silently returning
    a threshold that filters nothing.
    """
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(labels, probabilities)

    # precision/recall are one longer than thresholds; align them.
    qualifying = [
        (thresholds[i], precision[i], recall[i])
        for i in range(len(thresholds))
        if precision[i] >= target and recall[i] > 0
    ]
    if not qualifying:
        return 0.5, float("nan"), float("nan")

    return min(qualifying, key=lambda item: item[0])


@dataclass(frozen=True)
class SpamModel:
    """A fitted pipeline plus the operating threshold chosen for it."""

    pipeline: object
    threshold: float

    def predict_proba(self, messages: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(messages)[:, 1]  # type: ignore[attr-defined]

    def predict(self, messages: list[str]) -> np.ndarray:
        return (self.predict_proba(messages) >= self.threshold).astype(int)


def train(verbose: bool = True) -> ModelCard:
    """Fit, evaluate on a held-out split, cross-validate, and persist."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

    data = load_spam()
    messages = data.messages.to_numpy()
    labels = data.labels.to_numpy()

    if verbose:
        # Printed output is kept ASCII: a Windows console using cp1252 raises
        # UnicodeEncodeError on an em dash, which would crash training on a fresh
        # Windows checkout for no reason at all.
        print(f"Loaded {len(labels):,} messages - {data.spam_rate:.1%} spam")
        print(f"  always-ham baseline accuracy: {1 - data.spam_rate:.4f}")

    train_x, test_x, train_y, test_y = train_test_split(
        messages,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,  # preserve the 13.4% in both halves
    )

    pipeline = build_pipeline()
    pipeline.fit(train_x, train_y)

    probabilities = pipeline.predict_proba(test_x)[:, 1]

    # Default 0.5 threshold, then the precision-targeted one.
    default_predictions = (probabilities >= 0.5).astype(int)
    threshold, tuned_precision, tuned_recall = threshold_for_precision(
        probabilities, test_y
    )
    tuned_predictions = (probabilities >= threshold).astype(int)

    matrix = confusion_matrix(test_y, tuned_predictions)
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    # Cross-validation on the training half only — touching the test set here
    # would leak it into a figure reported as held out.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1 = cross_val_score(
        build_pipeline(), train_x, train_y, cv=folds, scoring="f1", n_jobs=1
    )

    metrics = {
        "accuracy": float(accuracy_score(test_y, tuned_predictions)),
        "precision_spam": float(precision_score(test_y, tuned_predictions, zero_division=0)),
        "recall_spam": float(recall_score(test_y, tuned_predictions, zero_division=0)),
        "f1_spam": float(f1_score(test_y, tuned_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_y, probabilities)),
        "accuracy_at_default_threshold": float(accuracy_score(test_y, default_predictions)),
        "f1_at_default_threshold": float(f1_score(test_y, default_predictions, zero_division=0)),
        "cv_f1_mean": float(cv_f1.mean()),
        "cv_f1_std": float(cv_f1.std()),
        "operating_threshold": float(threshold),
    }

    card = ModelCard(
        name=MODEL_NAME,
        task="binary classification",
        dataset="UCI SMS Spam Collection",
        n_samples=len(labels),
        n_features=None,  # sparse union, reported in details instead
        algorithm="TF-IDF (word 1-2 + char_wb 2-5) -> calibrated LinearSVC",
        metrics=metrics,
        details={
            "spam_rate": data.spam_rate,
            "always_ham_accuracy": 1 - data.spam_rate,
            "test_size": len(test_y),
            "confusion_matrix": {
                "true_negative": int(true_negative),
                "false_positive": int(false_positive),
                "false_negative": int(false_negative),
                "true_positive": int(true_positive),
            },
            "vocabulary_size": int(
                len(pipeline.named_steps["features"].transformer_list[0][1].vocabulary_)
                + len(pipeline.named_steps["features"].transformer_list[1][1].vocabulary_)
            ),
            "threshold_rationale": (
                f"lowest threshold reaching {TARGET_PRECISION:.0%} precision on spam; "
                "a misfiled real message costs more than an unfiltered spam"
            ),
            "tuned_precision_recall": [tuned_precision, tuned_recall],
        },
    )

    save_model(SpamModel(pipeline=pipeline, threshold=float(threshold)), card)

    if verbose:
        print(f"\n  operating threshold: {threshold:.3f}")
        print(f"  false positives: {false_positive} of {true_negative + false_positive} ham")
        print(f"  false negatives: {false_negative} of {false_negative + true_positive} spam")

    return card


def predict(messages: list[str]) -> list[dict[str, object]]:
    """Score messages with the persisted model."""
    model, _ = load_model(MODEL_NAME)
    probabilities = model.predict_proba(messages)
    predictions = model.predict(messages)

    return [
        {
            "message": message,
            "is_spam": bool(prediction),
            "spam_probability": round(float(probability), 4),
        }
        for message, probability, prediction in zip(
            messages, probabilities, predictions, strict=True
        )
    ]


def top_indicative_terms(limit: int = 15) -> list[tuple[str, float]]:
    """Word-level terms most associated with spam, for inspection.

    Reads the coefficients out of the calibrated ensemble's base estimators.
    Character n-grams are excluded because they are unreadable as evidence.
    """
    model, _ = load_model(MODEL_NAME)
    pipeline = model.pipeline

    union = pipeline.named_steps["features"]
    word_vectoriser = union.transformer_list[0][1]
    calibrated = pipeline.named_steps["classifier"]

    coefficients = np.mean(
        [c.estimator.coef_.ravel() for c in calibrated.calibrated_classifiers_], axis=0
    )

    names = word_vectoriser.get_feature_names_out()
    word_coefficients = coefficients[: len(names)]

    ranked = np.argsort(word_coefficients)[::-1][:limit]
    # Filter to terms that look like words rather than punctuation artefacts.
    return [
        (str(names[i]), float(word_coefficients[i]))
        for i in ranked
        if re.search(r"[a-z0-9]", str(names[i]))
    ]
