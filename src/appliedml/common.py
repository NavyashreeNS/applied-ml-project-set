"""Shared plumbing: model persistence and metric reporting.

The one opinion encoded here is that a trained artefact is worthless without the
metadata describing how it was produced. A bare ``.joblib`` file tells you nothing
about which dataset, which split, which library version, or what it scored — so
every save writes a sidecar JSON alongside it, and every service reads that
metadata back and exposes it.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

#: Split seed, fixed so every reported figure is reproducible.
RANDOM_STATE = 42
#: Held-out fraction. 20% of 201 cars is only 41 rows, which is why the car-price
#: model leans on cross-validation for its headline figure rather than one split.
TEST_SIZE = 0.2


@dataclass
class ModelCard:
    """What a trained artefact is, and how well it did.

    Deliberately not a free-form dict: a named field is a field someone remembered
    to fill in.
    """

    name: str
    task: str
    dataset: str
    n_samples: int
    n_features: int | None
    algorithm: str
    metrics: dict[str, float]
    #: Anything that does not fit a float — confusion matrices, class balance,
    #: feature importances.
    details: dict[str, Any] = field(default_factory=dict)
    trained_at: str = ""
    python_version: str = ""
    sklearn_version: str = ""

    def __post_init__(self) -> None:
        if not self.trained_at:
            self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not self.python_version:
            self.python_version = platform.python_version()
        if not self.sklearn_version:
            try:
                import sklearn

                self.sklearn_version = sklearn.__version__
            except ImportError:  # pragma: no cover
                self.sklearn_version = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_model(model: Any, card: ModelCard, directory: Path | None = None) -> tuple[Path, Path]:
    """Persist a fitted estimator and its card. Returns both paths."""
    import joblib

    directory = directory or MODELS_DIR
    directory.mkdir(parents=True, exist_ok=True)

    model_path = directory / f"{card.name}.joblib"
    card_path = directory / f"{card.name}.card.json"

    joblib.dump(model, model_path)
    card_path.write_text(json.dumps(card.to_dict(), indent=2), encoding="utf-8")

    return model_path, card_path


def load_model(name: str, directory: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Load a fitted estimator and its card.

    Raises a clear error naming the training command rather than a bare
    FileNotFoundError, because "model missing" almost always means "not trained
    yet" and the fix should be in the message.
    """
    import joblib

    directory = directory or MODELS_DIR
    model_path = directory / f"{name}.joblib"
    card_path = directory / f"{name}.card.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found — train it first with: python -m appliedml train {name}"
        )

    model = joblib.load(model_path)
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    return model, card


def format_metrics(card: ModelCard) -> str:
    """Human-readable summary, printed at the end of every training run."""
    lines = [
        f"{card.name} — {card.algorithm}",
        f"  dataset      {card.dataset}",
        f"  samples      {card.n_samples:,}"
        + (f"   features {card.n_features:,}" if card.n_features else ""),
        "  metrics",
    ]
    width = max((len(key) for key in card.metrics), default=0)
    for key, value in card.metrics.items():
        lines.append(f"    {key:<{width}}  {value:.4f}")
    return "\n".join(lines)
