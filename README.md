# California House Value Estimator

Predicts the median value of a California census district (1990 dollars) from location,
age, room/population/income figures and ocean proximity, using a Gradient Boosting
regression model. Part of "House Price Prediction with Regression and Ensemble Methods".

## Run locally

    pip install -r requirements.txt
    python train.py      # retrains, writes charts, results.csv, model.joblib
    python app.py        # open http://127.0.0.1:5000
    python -m unittest test_app   # run the test suite (10 tests)

Requires Python 3.13 (see `.python-version`).

## Model performance

Held-out test set (20% of 20,640 rows), plus 5-fold cross-validation RMSE used to pick the model:

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Linear Regression | 67,849 | 69,127 | 49,645 | 0.635 |
| Ridge Regression | 67,848 | 69,135 | 49,652 | 0.635 |
| Lasso Regression | 67,863 | 69,186 | 49,668 | 0.635 |
| Random Forest | 49,145 | 48,676 | 31,567 | 0.819 |
| **Gradient Boosting (deployed)** | **46,171** | **44,927** | **29,149** | **0.846** |

Gradient Boosting is selected by cross-validation RMSE (never by the test set) and beats
linear models by ~35% RMSE. Extra detail for the deployed model: MAPE 16.4%, 73.8% of
predictions within 20% of the actual value, versus an RMSE of 114,486 for a
predict-the-mean baseline.

Charts: `eda_distributions.png`, `eda_correlation.png`, `eda_map.png`, `results.png`,
`actual_vs_predicted.png`.

## User guide

Enter the district's location, house age, room, population, household and income figures,
choose ocean proximity, then press Predict.
Income is in units of $10,000 (3.5 = $35,000). The output is a district median in 1990
dollars, not a quote for one house.

## Known limitations

- **The target is capped at $500,000** in the dataset (992 rows, 4.8%). Predictions for
  luxury districts are clipped by this ceiling, which also caps the achievable R².
- **District-level, not house-level.** Features are census-tract aggregates (e.g.
  "total_rooms in the district"), so the model cannot price an individual property.
- **1990 dollars and California only** — no inflation adjustment, no other states.
- Features are limited to the 9 columns of the dataset; no square footage or school data.

## Deploy

Push this folder to GitHub, then either:
- Render: New > Web Service; build `pip install -r requirements.txt`; start `gunicorn app:app`.
- Heroku (paid): `heroku create`, then `git push heroku main`.

`Procfile` already specifies `web: gunicorn app:app`. In production the app validates
every field server-side (range checks on each input, whitelist on ocean proximity).

## Project structure

    train.py       EDA, model comparison, writes results.csv + model.joblib + charts
    features.py    feature engineering (rooms/persons per household, bedrooms per room)
    app.py         Flask app with the deployed Gradient Boosting pipeline
    test_app.py    unittest suite: model sanity checks + HTTP endpoint tests
    housing.csv    1990 California census data, from github.com/ageron/handson-ml2
