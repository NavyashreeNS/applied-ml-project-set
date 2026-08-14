# Applied ML Project Set

**Three models on three real public datasets, each taken past the notebook and served behind an HTTP endpoint — and each evaluated in the way that would expose it if it were wrong.**

A model nobody can call is a model nobody uses. That is why all three have a serving layer. But the throughline of this repo is not deployment, it is **evaluation**: every one of these three tasks has a way to score beautifully while being useless, and each module measures the thing that would otherwise hide.

| Project | Dataset | The trap | Serving |
|---|---|---|---|
| **Spam** | UCI SMS Spam Collection, 5,574 messages | 13.4% spam — always predicting "ham" scores 86.6% | FastAPI |
| **Car price** | UCI Automobile, 201 priced cars | a 20% test split is 41 cars; one Jaguar moves R² by points | Flask |
| **Housing** | California Housing, 20,640 districts | districts are spatially clustered, so a random split flatters the model badly | FastAPI |

All figures below are measured, reproducible with `python -m appliedml train all`, and written into a model card next to each artefact.

---

## 1. SMS spam classification

```
accuracy   0.9946          precision (spam)  0.9931
F1 (spam)  0.9796          recall    (spam)  0.9664
ROC-AUC    0.9979          5-fold CV F1      0.9657 ± 0.0082
```

On a 1,115-message held-out split: **1 false positive out of 966 ham, 5 false negatives out of 149 spam.**

**Accuracy is not the objective here, and the README leads with that on purpose.** The dataset is 13.4% spam, so a model that predicts "ham" for everything scores 86.6% and catches nothing. Precision, recall and F1 on the spam class are the real metrics; accuracy is reported for continuity.

**The two errors are not equally bad.** A false positive files a real message in a spam folder — possibly a message from a person, about something time-critical. A false negative shows the user one unwanted SMS. So the model exposes a tunable threshold and the trainer picks the *lowest* threshold that still reaches 99% precision on spam, keeping as much recall as that floor allows. That landed at **0.307** — lower than the default 0.5, because the classifier is well separated enough to afford it.

**What actually moved the numbers:** character n-grams. SMS spam is full of deliberate obfuscation — `FREE!!!`, `W1N`, `c@ll`, `Txt` — that word tokenisation destroys. Adding `char_wb` 2–5 grams alongside word 1–2 grams is the single change that improved recall most. `sublinear_tf` is there because a word repeated six times in a 20-word SMS is not six times the evidence.

The model is a `LinearSVC` wrapped in `CalibratedClassifierCV`. A linear SVM is a strong text baseline, but its raw decision function is not a probability and threshold tuning needs one, so calibration buys probabilities without giving up the margin.

Terms the fitted model finds most indicative of spam, in order:

```
uk · free · txt · com · reply · www · call · won · text · http · ringtoneking · co uk
```

Which is a reassuring sanity check: it learned premium-rate SMS marketing, not an artefact of the split.

```bash
python -m appliedml predict spam "WINNER!! Claim your FREE prize, txt WIN to 80086"
# → is_spam: true,  spam_probability: 0.9995
python -m appliedml predict spam "running late, see you at 7"
# → is_spam: false, spam_probability: 0.0020
```

---

## 2. Car price regression — served from Flask

```
out-of-fold R²    0.9156        out-of-fold MAE   $1,549
out-of-fold RMSE  $2,304        out-of-fold MAPE  11.1%
held-out R²       0.9482        median baseline MAE  $5,445
```

Prices span $5,118–$45,400 with a median of $10,295, so an MAE of $1,549 against a $5,445 median-prediction baseline is a real result rather than a restatement of the price distribution.

**n = 201 drives every decision in this module.** Two consequences:

- **A 20% test split is 41 cars.** One unusual Jaguar moves R² by several points. So the headline figure is `cross_val_predict` over 5 folds, giving every one of the 201 cars exactly one out-of-fold prediction — metrics computed over the whole dataset with nothing ever scored by a model that trained on it. The single held-out split is reported alongside (R² 0.9482) purely as a cross-check, and the fact that it is *higher* than the cross-validated figure is exactly the noise you would expect from 41 rows.
- **Preprocessing lives inside the pipeline.** Imputing or scaling before the split leaks test statistics into training, and with 41 test rows that leak is large enough to matter. It is also the easiest way to publish a number nobody can reproduce.

**Price is fitted in log space.** Errors on car prices are proportional, not absolute — being $2,000 out on a $5,000 car is a different mistake from $2,000 out on a $45,000 one. `LogTargetRegressor` makes the direction of that transform visible at the call site rather than hiding it in a wrapper, because a log-space metric reported as if it were a currency error is an easy and embarrassing mistake.

**Missing values are real here**: 37 cars have no `normalized_losses`, and a handful lack `bore`, `stroke`, `horsepower`, `peak_rpm` or `num_of_doors`. Those are median-imputed inside the pipeline. The 4 cars with **no price** are dropped rather than imputed — inventing the target is fabricating the thing being predicted.

Permutation importance, measured as the increase in MAE when a column is shuffled:

| feature | MAE increase |
|---|---:|
| `curb_weight` | $3,423 |
| `engine_size` | $1,510 |
| `highway_mpg` | $649 |
| `horsepower` | $499 |
| `city_mpg` | $437 |

Permutation rather than the model's internal importances, because those are computed on training data and inflate for high-cardinality categoricals — `make` has 22 levels here and would otherwise dominate the chart for the wrong reason.

```bash
python -m appliedml serve flask
curl -X POST localhost:5000/predict -H 'content-type: application/json' -d '{
  "make":"toyota","body_style":"sedan","drive_wheels":"fwd","fuel_type":"gas",
  "curb_weight":2094,"engine_size":98,"horsepower":70,"highway_mpg":37
}'
```

Partial records are accepted — the frame is reindexed to the exact columns the model was fitted on, and omitted fields are imputed. The response reports `imputed_fields` so a caller can tell a well-specified prediction from one assembled mostly out of medians, and the service warns outright if *none* of the load-bearing features was supplied. `GET /model` returns the full model card: metrics, dataset, and the library versions the artefact was built with.

---

## 3. California housing with a Random Forest — served from FastAPI

```
random split      R² 0.8056     MAE 0.3318  ($33,180)
BLOCKED split     R² −0.1293    MAE 0.7883  ($78,830)
median baseline              MAE 0.8740
```

**This is the most useful result in the repo, and it is a negative one.**

The model scores R² 0.81 on a random split, which looks respectable. On a *geographically blocked* split — train on everything south of the 80th latitude percentile, test on everything north — it scores **R² −0.13**, meaning it is worse than predicting the training median. Its MAE of 0.788 is barely better than the 0.874 you get from a constant.

The reason is that districts are spatially clustered. Neighbouring districts have near-identical features and near-identical targets, so a random split puts near-duplicates on both sides of the divide and the model is rewarded for something close to memorisation. Ask it to generalise to a region it has never seen — which is what "predict house prices" means in production — and it has learned much less than the first number suggests.

**Both figures ship in every API response**, not just in this README:

```json
{
  "predictions": [{ "predicted_value_100k": 4.347, "predicted_value_usd": 434702 }],
  "evaluation_caveat": {
    "random_split_r2": 0.8056,
    "geographically_blocked_r2": -0.1293,
    "note": "Districts are spatially clustered, so a random split leaves near-duplicate neighbours on both sides and flatters the model…"
  }
}
```

**The target is also censored.** Every district whose true median value exceeded $500,000 is recorded as exactly 5.00001 — **4.8% of the data**. Those rows are a clipped ceiling, not observations, and error there is bounded by the censoring rather than by the model. Measured separately:

```
MAE below the cap   0.3105        MAE at the cap   0.7878
```

2.5× worse at the ceiling, and no amount of modelling fixes it. A single MAE that averages the two silently takes credit for a limit it did not overcome.

Feature importance (from the blocked-split model):

| feature | importance |
|---|---:|
| `MedInc` | 0.357 |
| `Longitude` | 0.131 |
| `rooms_per_person` *(engineered)* | 0.126 |
| `AveOccup` | 0.101 |
| `Latitude` | 0.073 |
| `bedroom_ratio` *(engineered)* | 0.071 |

Two of the top six are engineered ratios. `AveRooms` and `AveBedrms` separately are less informative than the proportion of rooms that are bedrooms — that ratio distinguishes a family suburb from a district of studios. There is deliberately **no `StandardScaler`** in this pipeline: trees do not need feature scaling, and including one would be cargo-culting.

FastAPI is used here for a concrete reason rather than fashion. Pydantic gives per-field bounds — `MedInc > 0`, `Latitude` in [32, 42] — so a caller sending `MedInc: -3` gets a 422 naming the field instead of a confidently wrong prediction, and the OpenAPI schema at `/docs` comes free.

Unlike the car-price service, this one **refuses partial records**. All eight features are load-bearing (median income alone is 36% of the importance), so imputing a missing one would produce a confident number from an input that was never supplied.

```bash
python -m appliedml serve fastapi   # http://127.0.0.1:8000/docs
```

---

## Running it

```bash
git clone https://github.com/NavyashreeNS/applied-ml-project-set.git
cd applied-ml-project-set
pip install -e ".[dev]"

python -m appliedml train all       # downloads the datasets, trains all three
python -m appliedml card spam       # inspect a model card
python -m appliedml serve flask     # car price, port 5000
python -m appliedml serve fastapi   # housing + spam, port 8000
```

Datasets are downloaded on first use and cached under `data/raw/` (gitignored). Trained artefacts land in `models/` as a `.joblib` plus a `.card.json` sidecar.

**Every save writes that sidecar**, and it is the one opinion the shared code enforces: a bare `.joblib` tells you nothing about which dataset, which split, which library versions, or what it scored. Both services read the card back and expose it, because a prediction whose provenance you cannot query is not deployable.

```
src/appliedml/
├── datasets.py            download, cache, parse, sanity-check
├── spam.py                TF-IDF word+char → calibrated LinearSVC, threshold tuning
├── carprice.py            ColumnTransformer → HistGradientBoosting on log(price)
├── housing.py             ratio features → RandomForest, blocked-split evaluation
├── common.py              ModelCard, persistence, metric formatting
├── serving/flask_app.py   car price
├── serving/fastapi_app.py housing + spam
└── cli.py
tests/                     39 tests, standard-library unittest
```

---

## Tests

```bash
python -m unittest discover -s tests -t .
```

**39 tests, all passing.** They cover the logic where being wrong is *silent* — a threshold chosen by the wrong rule, a log transform applied in one direction only, a "geographic" split that isn't actually geographic. All of those produce a plausible number rather than an error.

- **`test_units`** — the threshold rule picks the lowest qualifying threshold and falls back honestly when the precision floor is unreachable; the log-target regressor round-trips through the inverse transform (forgetting it would return ~9.2 instead of ~$10,000) and is a properly clonable scikit-learn estimator; the housing ratios are derived correctly, don't mutate their input, and don't turn a zero denominator into a zero ratio; the feature function is importable at module level so the pipeline actually pickles; the blocked split really does separate by latitude with no overlap; the spam pipeline keeps both word *and* character analysers
- **`test_serving`** — both apps import with no artefacts present and report the gap via `/health`; malformed bodies, empty batches, unknown field names, out-of-range values and missing required fields all produce the right 4xx with the offending field named; predictions fall inside the training range; every housing response carries the blocked-split caveat; obvious spam and obvious ham are separated

Prediction tests skip with a message when a model has not been trained, rather than passing vacuously.

Two bugs came out of writing these rather than out of reading the code: the Flask endpoint 500'd on any partial car record (pandas does not invent missing columns — the comment claiming it did was simply wrong), and the housing API's two value fields were rounded independently so they disagreed by $2.24. Both are fixed, and the tests that caught them are the ones above.

---

## Honest limitations

**The spam dataset is 2011-vintage UK/Singapore SMS.** 99.5% accuracy on it says little about SMS spam in India in 2026, let alone WhatsApp or email. The pipeline would transfer; the fitted vocabulary would not.

**201 cars is a small dataset by any standard**, and the UCI Automobile data is from 1985 — the prices are historical, the makes partly extinct. It is a legitimate regression benchmark and an illegitimate valuation tool.

**No hyperparameter search.** Parameters were chosen from defensible reasoning about dataset size (shallow trees on 201 rows, `min_samples_leaf=2` on 20,640) rather than tuned. A proper nested cross-validated search would likely find a little more, and would need to be nested to avoid the leak this repo is otherwise careful about.

**The housing model is not fit for use, and the repo says so in the response body.** That is the finding, not a defect to be hidden.

**No monitoring, no drift detection, no auth, no rate limiting.** Both services are development servers — `app.run()` and `uvicorn.run()`. Production would want a WSGI/ASGI server, request logging with prediction IDs, and input-distribution monitoring so the first sign of drift is not a user complaint.

**What I'd do next.** Spatial cross-validation for housing rather than one blocked split, so the generalisation gap has an error bar. A nested CV search for all three. And for the car model, calibrated prediction *intervals* — a point estimate of $9,400 without a range is close to useless for anyone actually pricing a car.

---

## Licence

MIT — see [LICENSE](LICENSE).
