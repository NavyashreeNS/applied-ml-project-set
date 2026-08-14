"""FastAPI service for the housing model, and for spam classification.

Chosen over Flask here for one concrete reason rather than fashion: Pydantic gives
per-field validation with bounds, and FastAPI turns those models into an OpenAPI
schema automatically. For a numeric model with eight bounded inputs that is real
value — a caller sending ``MedInc: -3`` gets a 422 naming the field instead of a
confidently wrong prediction.

The response carries the honest evaluation caveat with every prediction. This model
scores R² 0.81 on a random split and −0.13 on a geographically blocked one, and a
service that returns the number without that context is misrepresenting it.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..common import load_model
from ..housing import MODEL_NAME as HOUSING_MODEL
from ..housing import predict as predict_housing
from ..spam import MODEL_NAME as SPAM_MODEL
from ..spam import predict as predict_spam

app = FastAPI(
    title="Applied ML — housing and spam",
    description=(
        "Median house value regression on California Housing, and SMS spam "
        "classification. Both models report their evaluation caveats in the "
        "response rather than only in the README."
    ),
    version="0.1.0",
)


class District(BaseModel):
    """One California district. Bounds come from the observed data ranges."""

    MedInc: float = Field(..., gt=0, le=20, description="Median income, $10,000s")
    HouseAge: float = Field(..., ge=1, le=52, description="Median house age, years")
    AveRooms: float = Field(..., gt=0, le=150, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=40, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, le=40_000, description="District population")
    AveOccup: float = Field(..., gt=0, le=1_500, description="Average household occupancy")
    Latitude: float = Field(..., ge=32, le=42, description="Degrees north")
    Longitude: float = Field(..., ge=-125, le=-114, description="Degrees east (negative)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "MedInc": 8.3252,
                    "HouseAge": 41.0,
                    "AveRooms": 6.984,
                    "AveBedrms": 1.024,
                    "Population": 322.0,
                    "AveOccup": 2.556,
                    "Latitude": 37.88,
                    "Longitude": -122.23,
                }
            ]
        }
    }


class DistrictBatch(BaseModel):
    districts: list[District] = Field(..., min_length=1, max_length=500)


class MessageBatch(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=1_000)


def _load(name: str) -> tuple[Any, dict[str, Any]]:
    try:
        return load_model(name)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/health")
def health() -> dict[str, Any]:
    """Reports which artefacts are actually present."""
    status = {}
    for name in (HOUSING_MODEL, SPAM_MODEL):
        try:
            load_model(name)
            status[name] = "loaded"
        except FileNotFoundError:
            status[name] = "not trained"
    return {"status": "ok", "models": status}


@app.get("/model/{name}")
def model_card(name: str) -> dict[str, Any]:
    """Metrics, dataset and provenance for one artefact."""
    if name not in (HOUSING_MODEL, SPAM_MODEL):
        raise HTTPException(status_code=404, detail=f"no model named {name!r}")
    _, card = _load(name)
    return card


@app.post("/predict/housing")
def housing_endpoint(batch: DistrictBatch) -> dict[str, Any]:
    """Predict median house value for one or more districts."""
    _, card = _load(HOUSING_MODEL)

    records = [district.model_dump() for district in batch.districts]
    try:
        predictions = predict_housing(records)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"prediction failed: {error}") from error

    metrics = card.get("metrics", {})
    return {
        "predictions": predictions,
        # Shipped with every response on purpose: the random-split figure alone
        # would overstate what this model can do on an unfamiliar region.
        "evaluation_caveat": {
            "random_split_r2": metrics.get("r2"),
            "geographically_blocked_r2": metrics.get("blocked_r2"),
            "note": (
                "Districts are spatially clustered, so a random split leaves "
                "near-duplicate neighbours on both sides and flatters the model. On "
                "a latitude-blocked split it does not generalise. Treat predictions "
                "for regions unlike the training data with suspicion."
            ),
        },
    }


@app.post("/predict/spam")
def spam_endpoint(batch: MessageBatch) -> dict[str, Any]:
    """Classify SMS messages as spam or ham."""
    _, card = _load(SPAM_MODEL)

    cleaned = [message for message in batch.messages if message.strip()]
    if not cleaned:
        raise HTTPException(status_code=400, detail="every message was empty")

    try:
        predictions = predict_spam(cleaned)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"prediction failed: {error}") from error

    metrics = card.get("metrics", {})
    return {
        "predictions": predictions,
        "operating_point": {
            "threshold": metrics.get("operating_threshold"),
            "precision_spam": metrics.get("precision_spam"),
            "recall_spam": metrics.get("recall_spam"),
            "note": (
                "The threshold is tuned for high precision, because filing a real "
                "message as spam costs more than letting one spam through. Raising "
                "recall means accepting more false positives."
            ),
        },
    }


def main() -> None:
    """Development server."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
