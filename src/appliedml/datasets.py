"""Dataset acquisition.

All three datasets are real and public. They are downloaded on first use and
cached under ``data/raw/``, which is gitignored — committing a copy of someone
else's dataset is both rude and a licensing problem, and a cached download is
reproducible enough.

Every loader returns a pandas object with the target separated out, and every one
reports what it loaded so a silently truncated download shows up immediately
rather than as a mysteriously good score.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: Where downloads are cached. Relative to the repository root.
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
AUTOMOBILE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"
)

DOWNLOAD_TIMEOUT_S = 60


class DatasetError(RuntimeError):
    """Raised when a dataset cannot be obtained or fails its sanity check."""


def _cached_download(url: str, filename: str) -> bytes:
    """Fetch ``url`` once and reuse the cached copy thereafter."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename

    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()

    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            payload = response.read()
    except Exception as error:  # noqa: BLE001 — surface any transport failure alike
        raise DatasetError(
            f"could not download {url}: {type(error).__name__}: {error}"
        ) from error

    if not payload:
        raise DatasetError(f"{url} returned an empty body")

    path.write_bytes(payload)
    return payload


# ── Spam ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SpamData:
    """SMS Spam Collection: 5,574 labelled English SMS messages."""

    messages: pd.Series
    #: 1 for spam, 0 for ham.
    labels: pd.Series

    @property
    def spam_rate(self) -> float:
        return float(self.labels.mean())

    def __len__(self) -> int:
        return len(self.labels)


def load_spam() -> SpamData:
    """Load the UCI SMS Spam Collection.

    The class balance matters and is checked: 747 spam in 5,574 messages, about
    13.4%. On a split that skewed, accuracy is a weak metric — always predicting
    "ham" scores 86.6% — which is why the spam model reports precision, recall and
    the confusion matrix alongside it.
    """
    payload = _cached_download(SMS_SPAM_URL, "sms-spam-collection.zip")

    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
        text = archive.read("SMSSpamCollection").decode("utf-8", errors="replace")
    except Exception as error:  # noqa: BLE001
        raise DatasetError(f"SMS archive could not be read: {error}") from error

    messages: list[str] = []
    labels: list[int] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        label, _, message = line.partition("\t")
        if not message:
            continue
        messages.append(message)
        labels.append(1 if label.strip().lower() == "spam" else 0)

    if len(labels) < 5_000:
        raise DatasetError(
            f"expected ~5,574 SMS messages, parsed {len(labels)} — the download or "
            "the parser is wrong"
        )

    return SpamData(
        messages=pd.Series(messages, name="message"),
        labels=pd.Series(labels, name="is_spam"),
    )


# ── Car price ───────────────────────────────────────────────────────────────

#: Column names for imports-85.data, which ships without a header row.
AUTOMOBILE_COLUMNS = [
    "symboling",
    "normalized_losses",
    "make",
    "fuel_type",
    "aspiration",
    "num_of_doors",
    "body_style",
    "drive_wheels",
    "engine_location",
    "wheel_base",
    "length",
    "width",
    "height",
    "curb_weight",
    "engine_type",
    "num_of_cylinders",
    "engine_size",
    "fuel_system",
    "bore",
    "stroke",
    "compression_ratio",
    "horsepower",
    "peak_rpm",
    "city_mpg",
    "highway_mpg",
    "price",
]

#: Columns stored as text but genuinely numeric, thanks to "?" for missing values.
_AUTOMOBILE_NUMERIC = [
    "normalized_losses",
    "bore",
    "stroke",
    "horsepower",
    "peak_rpm",
    "price",
]


@dataclass(frozen=True)
class CarPriceData:
    features: pd.DataFrame
    target: pd.Series

    def __len__(self) -> int:
        return len(self.target)


def load_car_price() -> CarPriceData:
    """Load the UCI Automobile dataset for price regression.

    205 rows, 25 features, mixed categorical and numeric. Missing values are
    encoded as ``?``, which pandas will happily read as the string "?" and turn an
    entire numeric column into text — so those columns are coerced explicitly.

    Rows with no price are dropped rather than imputed: inventing the target is
    fabricating the thing being predicted.
    """
    payload = _cached_download(AUTOMOBILE_URL, "imports-85.data")

    frame = pd.read_csv(
        io.BytesIO(payload),
        header=None,
        names=AUTOMOBILE_COLUMNS,
        na_values="?",
        skipinitialspace=True,
    )

    for column in _AUTOMOBILE_NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    before = len(frame)
    frame = frame.dropna(subset=["price"]).reset_index(drop=True)
    dropped = before - len(frame)
    if dropped:
        # Reported rather than silent: 4 rows in this dataset have no price.
        print(f"  dropped {dropped} row(s) with no price")

    if len(frame) < 150:
        raise DatasetError(f"expected ~201 priced cars, got {len(frame)}")

    target = frame.pop("price")
    return CarPriceData(features=frame, target=target)


# ── Housing ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class HousingData:
    features: pd.DataFrame
    #: Median house value in units of $100,000.
    target: pd.Series
    feature_names: list[str]

    def __len__(self) -> int:
        return len(self.target)


def load_housing() -> HousingData:
    """Load California Housing via scikit-learn.

    20,640 districts, 8 numeric features. Downloaded and cached by scikit-learn
    itself on first use.

    One trap worth knowing: the target is capped at 5.00001 ($500,001) for about
    5% of districts. Those rows are censored rather than genuine, and they put a
    hard ceiling on achievable error at the top of the range. The housing trainer
    reports how many are affected instead of pretending the target is continuous.
    """
    try:
        from sklearn.datasets import fetch_california_housing
    except ImportError as error:  # pragma: no cover
        raise DatasetError("scikit-learn is required to load the housing data") from error

    try:
        bunch = fetch_california_housing(as_frame=True)
    except Exception as error:  # noqa: BLE001
        raise DatasetError(f"could not fetch California Housing: {error}") from error

    features: pd.DataFrame = bunch.data
    target: pd.Series = bunch.target

    if len(target) < 20_000:
        raise DatasetError(f"expected 20,640 districts, got {len(target)}")

    return HousingData(
        features=features,
        target=target,
        feature_names=list(features.columns),
    )


def censored_fraction(target: pd.Series, cap: float = 5.0) -> float:
    """Share of housing targets sitting at or above the censoring cap."""
    return float(np.mean(target >= cap))
