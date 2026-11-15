"""
run_ann_experiment.py
=====================
Experiment runner for the Cherry Blossom ML project (v3: feature sets + cutoff).

INPUT DATA EXPECTED
-------------------
X: a DataFrame with columns 'station' (string), 'year' (number), and the
   365 daily temperature columns in chronological order. Column '0.0' is
   JUNE 1 OF THE PREVIOUS YEAR and '364.0' is May 31 of `year` (leap days
   removed), so Jan 1 = day 214 and Mar 1 = day 273.
   Every column except 'station' and 'year' is treated as a temperature:
   drop 'lat', 'lon' and any other extra column first.
   Pass RAW, unscaled X. All scaling and encoding happens inside the
   Pipeline and is fit on training rows only.
y: full-bloom date as a calendar DOY (Jan 1 = 1), as a Series or array
   (raveled inside). Note: a different day count from the temperature
   columns (temperature day = calendar DOY + 213 in non-leap years).

CONTENTS
--------
GlobalStandardScaler   one mean and one std over all values (fit on train)
build_preprocessor     ColumnTransformer chosen by `features` + `normalization`
run_ann_experiment     fit one MLPRegressor pipeline, return (model, results)

LABELS (exact strings)
----------------------
features:
    "temp"               temperatures only
    "temp+station"       temperatures + one-hot station
    "temp+station+year"  temperatures + one-hot station + scaled year
normalization (applies to the TEMPERATURES only):
    "per_column_zscore"  StandardScaler (one mean/std per column)
    "global_zscore"      GlobalStandardScaler (one mean/std overall)
    "none"               no scaling
Year always gets a StandardScaler; station is one-hot (no scaling).

CUTOFF
------
cutoff_doy=N keeps only the first N temperature columns (days 0..N-1),
counted from June 1 of the previous year. Despite the name, N is NOT a
calendar DOY.
    365  retrospective track: Jun 1 - May 31, includes post-bloom days
    273  forecast track: Jun 1 - Feb 28, predict on Mar 1. The earliest
         bloom in the data is calendar DOY 79 (Mar 20) = day 292.
    60   old label: Jun 1 - Jul 30 of the previous year (summer only),
         NOT "about Mar 1" as an earlier version of this docstring said.

NOTES
-----
- Unseen stations at predict time become all-zero station columns.
- Selection metric: validation MAE; the test set stays untouched.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


VALID_NORMALIZATIONS = ("global_zscore", "per_column_zscore", "none")
VALID_FEATURES = ("temp", "temp+station", "temp+station+year")


class GlobalStandardScaler(BaseEstimator, TransformerMixin):
    """Scale with ONE mean and ONE std computed over all values in X.

    Statistics are learned in fit() and stored as mean_ and std_, then
    reused by transform() on any data (validation/test get train stats).
    """

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.mean_ = X.mean()
        self.std_ = X.std()
        return self

    def transform(self, X):
        X = np.asarray(X)
        return (X - self.mean_) / self.std_


def build_preprocessor(features, normalization, temp_cols):
    """Return a ColumnTransformer for the requested feature set."""
    if features not in VALID_FEATURES:
        raise ValueError(
            f"Unknown features: {features!r}. Use one of {VALID_FEATURES}."
        )
    if normalization not in VALID_NORMALIZATIONS:
        raise ValueError(
            f"Unknown normalization: {normalization!r}. "
            f"Use one of {VALID_NORMALIZATIONS}."
        )

    # normalization picks the scaler for the temperatures only
    if normalization == "per_column_zscore":
        temp_scaler = StandardScaler()
    elif normalization == "global_zscore":
        temp_scaler = GlobalStandardScaler()
    else:  # "none"
        temp_scaler = "passthrough"

    transformers = [("temp", temp_scaler, temp_cols)]

    parts = features.split("+")
    if "year" in parts:
        transformers.append(("year", StandardScaler(), ["year"]))
    if "station" in parts:
        transformers.append((
            "station",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ["station"],
        ))

    # columns not listed (e.g. station/year in "temp") are dropped
    return ColumnTransformer(transformers)


def run_ann_experiment(
    X_train_data,
    X_val_data,
    y_train_data,
    y_val_data,
    features="temp+station",
    normalization="per_column_zscore",
    cutoff_doy=365,
    hidden_layer_sizes=(32,),
    learning_rate_init=0.0005,
    max_iter=1000,
    activation="relu",
    alpha=0.0001,
    random_state=42,
    plot=True,
    verbose=True,
):
    # 0. Temperature columns = everything except station and year,
    #    keeping only the days before the cutoff
    all_temp_cols = [c for c in X_train_data.columns if c not in ("station", "year")]

    if not (1 <= cutoff_doy <= len(all_temp_cols)):
        raise ValueError(
            f"cutoff_doy must be between 1 and {len(all_temp_cols)}, got {cutoff_doy}."
        )
    temp_cols = all_temp_cols[:cutoff_doy]

    y_train_arr = np.ravel(y_train_data)
    y_val_arr = np.ravel(y_val_data)

    # 1. Build model (label validation happens inside build_preprocessor)
    prep = build_preprocessor(features, normalization, temp_cols)

    nn = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        alpha=alpha,
        random_state=random_state,
    )

    model = Pipeline([("prep", prep), ("nn", nn)])

    # 2. Train (preprocessing is fit on training rows only)
    model.fit(X_train_data, y_train_arr)

    # 3. Predict
    y_train_pred = model.predict(X_train_data)
    y_val_pred = model.predict(X_val_data)

    # 4. Evaluate
    train_mae = mean_absolute_error(y_train_arr, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train_arr, y_train_pred))
    train_r2 = r2_score(y_train_arr, y_train_pred)

    val_mae = mean_absolute_error(y_val_arr, y_val_pred)
    val_rmse = np.sqrt(mean_squared_error(y_val_arr, y_val_pred))
    val_r2 = r2_score(y_val_arr, y_val_pred)

    fitted_nn = model.named_steps["nn"]

    if verbose:
        print(f"features={features} | normalization={normalization} | "
              f"cutoff_doy={cutoff_doy} | arch={hidden_layer_sizes} | "
              f"alpha={alpha} | seed={random_state}")
        print("TRAINING   MAE {:.3f}  RMSE {:.3f}  R2 {:.3f}".format(
            train_mae, train_rmse, train_r2))
        print("VALIDATION MAE {:.3f}  RMSE {:.3f}  R2 {:.3f}".format(
            val_mae, val_rmse, val_r2))
        print(f"Iterations: {fitted_nn.n_iter_}   Final loss: {fitted_nn.loss_:.3f}")

    # 5. Plots
    if plot:
        plt.figure(figsize=(7, 7))
        plt.scatter(y_val_arr, y_val_pred)
        plt.plot([y_val_arr.min(), y_val_arr.max()],
                 [y_val_arr.min(), y_val_arr.max()])
        plt.xlabel("Actual flowering date (DOY)")
        plt.ylabel("Predicted flowering date (DOY)")
        plt.title("Neural Network: Predicted vs. Actual")
        plt.show()

        plt.figure(figsize=(7, 5))
        plt.plot(fitted_nn.loss_curve_)
        plt.xlabel("Iteration")
        plt.ylabel("Training loss")
        plt.title("Neural Network Training Loss")
        plt.show()

    # 6. Return model and metrics
    results = {
        "train_mae": train_mae,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "iterations": fitted_nn.n_iter_,
        "loss": fitted_nn.loss_,
        "architecture": str(hidden_layer_sizes),
        "alpha": alpha,
        "random_state": random_state,
        "features": features,
        "normalization": normalization,
        "cutoff_doy": cutoff_doy,
    }

    return model, results