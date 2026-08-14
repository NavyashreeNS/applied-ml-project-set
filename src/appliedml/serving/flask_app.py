"""Flask service for the car price regressor.

A model nobody can call is a model nobody uses, which is the whole reason these
three projects have a serving layer at all rather than stopping at a notebook.

Three things this does that a minimal Flask wrapper usually doesn't:

* **Loads the model once, at import.** Loading inside the handler would re-read the
  artefact on every request and turn a 2 ms prediction into a 300 ms one.
* **Exposes the model card.** ``GET /model`` returns the metrics, dataset and
  library versions the artefact was built with. A prediction whose provenance you
  cannot query is not deployable.
* **Validates the payload and says what was wrong.** Returning 400 with the offending
  field beats a 500 from deep inside a ColumnTransformer.
"""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, request

from ..carprice import CATEGORICAL, MODEL_NAME, predict
from ..common import load_model

app = Flask(__name__)

#: Loaded eagerly so a missing artefact fails at startup rather than on first
#: request. `None` when untrained, which /health reports honestly.
_model: Any = None
_card: dict[str, Any] = {}
_load_error: str | None = None

try:
    _model, _card = load_model(MODEL_NAME)
except FileNotFoundError as error:
    _load_error = str(error)


#: The fields the model was trained on and can genuinely use.
EXPECTED_FIELDS = CATEGORICAL + [
    "symboling",
    "normalized_losses",
    "wheel_base",
    "length",
    "width",
    "height",
    "curb_weight",
    "engine_size",
    "bore",
    "stroke",
    "compression_ratio",
    "horsepower",
    "peak_rpm",
    "city_mpg",
    "highway_mpg",
]

#: The features permutation importance found actually matter. A request missing all
#: of these will be imputed into a prediction near the dataset median, which is
#: technically a number and practically useless — so it is warned about.
LOAD_BEARING = ["curb_weight", "engine_size", "horsepower", "highway_mpg"]


@app.get("/health")
def health() -> tuple[Any, int]:
    if _load_error:
        return jsonify({"status": "unavailable", "reason": _load_error}), 503
    return jsonify({"status": "ok", "model": MODEL_NAME}), 200


@app.get("/model")
def model_card() -> tuple[Any, int]:
    """Metrics, dataset and provenance of the loaded artefact."""
    if _load_error:
        return jsonify({"error": _load_error}), 503
    return jsonify(_card), 200


@app.post("/predict")
def predict_price() -> tuple[Any, int]:
    """Predict the price of one car or a batch.

    Accepts either a single object or ``{"cars": [...]}``.
    """
    if _load_error:
        return jsonify({"error": _load_error}), 503

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "expected a JSON body"}), 400

    records = payload.get("cars") if isinstance(payload, dict) and "cars" in payload else payload
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return jsonify({"error": "expected an object or a non-empty 'cars' array"}), 400
    if len(records) > 500:
        return jsonify({"error": "at most 500 cars per request"}), 400

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            return jsonify({"error": f"cars[{index}] is not an object"}), 400
        unknown = set(record) - set(EXPECTED_FIELDS)
        if unknown:
            return (
                jsonify(
                    {
                        "error": f"cars[{index}] has unknown field(s): {sorted(unknown)}",
                        "expected": EXPECTED_FIELDS,
                    }
                ),
                400,
            )

    try:
        predictions = predict(records)
    except Exception as error:  # noqa: BLE001 — never leak a stack trace to a caller
        return jsonify({"error": f"prediction failed: {error}"}), 500

    warnings = []
    for index, record in enumerate(records):
        missing = [field for field in LOAD_BEARING if field not in record]
        if len(missing) == len(LOAD_BEARING):
            warnings.append(
                f"cars[{index}] supplied none of {LOAD_BEARING}; the prediction is "
                "essentially the dataset median and should not be relied on"
            )

    body: dict[str, Any] = {"predictions": predictions}
    if warnings:
        body["warnings"] = warnings

    return jsonify(body), 200


def main() -> None:
    """Development server. Use a WSGI server such as gunicorn in production."""
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
