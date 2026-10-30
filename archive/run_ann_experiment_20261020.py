"""
ann_experiment.py
=================
Reusable experiment runner for the Cherry Blossom ML project.

PROJECT CONTEXT
---------------
Goal: predict the first flowering date (day of year, DOY) of Japanese
Somei-Yoshino cherry blossoms from historical daily mean temperatures,
and learn what different models reveal about the temperature-flowering
relationship.

Data (prepared in the archived notebook, loaded from disk in the new one):
  - Features: 365 daily mean temperatures per station-year row,
    ordered chronologically from January 1 to December 31.
  - Target: observed flowering date as DOY.
  - 4,921 station-year rows after removing missing observations.
  - Split: 60% train / 20% validation / 20% test, saved as indices.
    The test set has NOT been evaluated and must stay untouched
    until final model selection.

Key findings carried over from the archive notebook:
  - Linear Regression baseline (raw temperatures, unscaled):
      validation MAE 2.775 days, RMSE 3.690, R2 0.881.
  - With per-column StandardScaler, every tested ANN lost to Linear
    Regression (best validation MAE about 3.89 days).
  - With global z-score normalization (one mean/std for all values,
    fit on training data only), ANN validation MAE fell to about
    1.92 days, with best alpha clustering near 100.

WHAT THIS FILE CONTAINS
-----------------------
run_ann_experiment(...)
    Builds an MLPRegressor (optionally inside a Pipeline with a
    per-column StandardScaler), fits it on the training data, and
    evaluates MAE, RMSE, and R2 on training and validation data.
    Optionally plots predicted-vs-actual and the training-loss curve.
    Returns (fitted_model, results_dict).

    The results dict records every setting that defines the experiment
    (architecture, alpha, random_state, scale_features, normalization)
    so each row of a results table is self-describing.

CONVENTIONS
-----------
Normalization labels (use these exact strings, never variants):
    "global_zscore"      data passed in is globally z-scored;
                         call with scale_features=False
    "per_column_zscore"  raw data passed in; the Pipeline's
                         StandardScaler does the scaling;
                         call with scale_features=True
    "none"               raw data, no scaling of any kind;
                         call with scale_features=False

The `normalization` argument is a LABEL for the results table. It does
not apply any scaling itself. Scaling happens either before the call
(global z-score) or inside the Pipeline (scale_features=True).

Selection metric: validation MAE (primary), supported by validation
RMSE and R2. The train-validation gap is a diagnostic, not a selection
criterion.

KNOWN LIMITATIONS
-----------------
  - Models use all 365 days, including temperatures after flowering,
    so results are a retrospective experiment, not an operational
    forecast.
  - Random station-year splitting does not test generalization to
    unseen stations or future years.
  - One random_state per configuration: small differences between
    configurations may be seed noise. Repeat across seeds before
    drawing conclusions.

TODO
----
  - Validate that scale_features and normalization are consistent
    (raise ValueError on contradictory combinations).
  - Append each run's results to a CSV as the source of truth.

Last updated: 2026-10-19
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import BaseEstimator, TransformerMixin


VALID_NORMALIZATIONS = ("global_zscore", "per_column_zscore", "none")


class GlobalStandardScaler(BaseEstimator, TransformerMixin):
    """Scale with ONE mean and ONE std computed over all values in X.

    Unlike StandardScaler (365 means and stds, one per column), this
    keeps relative variability between days. Statistics are learned in
    fit() and stored on the instance as mean_ and std_, then reused by
    transform() on any data, so validation and test data receive the
    training statistics.
    """

    def fit(self, X, y=None): #self refers to the scaler object, the instance of the class
        X = np.asarray(X) #converts a DF to a plain NP array so that .mean() returens one # for the whole array
        self.mean_ = X.mean()   #instance attribute, the mean of ALL values in X
        self.std_ = X.std()     #instance attribute: the std of ALL values in X
        return self #lets SKLearn chain calls, pipeline will use this

    def transform(self, X):
        X = np.asarray(X)
        return (X - self.mean_) / self.std_

    #This is critical to actually retain the global scaling means and std later, as shown below in a use case 
    # scaler = GlobalStandardScaler()   # an empty scaler: no mean_ or std_ yet
    #scaler.fit(X_train)               # now it has learned and stored them
    #print(scaler.mean_)               # the number lives on the scaler
    #print(scaler.std_)

 


def run_ann_experiment(
    X_train_data,
    X_val_data,
    y_train_data,
    y_val_data,
    hidden_layer_sizes=(32,),
    learning_rate_init=0.0005,
    max_iter=1000,
    activation="relu",
    alpha=0.0001,
    normalization="per_column_zscore",
    random_state=42,
    plot=True
):
    # 0. Validate scaling settings before doing any work

    # Rule 1: the label must be one of the known strings
    if normalization not in VALID_NORMALIZATIONS:
        raise ValueError(
            f"Unknown normalization label: {normalization!r}. "
            f"Use one of {VALID_NORMALIZATIONS}."
        )


    
####################    
    # 1. Build model
    nn = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        alpha=alpha,
        random_state=random_state
    )


    #Determine normalization type for pipeline based on input
    if normalization == "per_column_zscore":
        steps = [("scaler", StandardScaler()), ("nn", nn)]
    elif normalization == "global_zscore":
        steps = [("scaler", GlobalStandardScaler()), ("nn", nn)]
    else:  # "none"
        steps = [("nn", nn)]

    model = Pipeline(steps)

    # 2. Train
    model.fit(X_train_data, y_train_data)

    # 3. Predict
    y_train_pred = model.predict(X_train_data)
    y_val_pred = model.predict(X_val_data)

    # 4. Evaluate
    train_mae = mean_absolute_error(
        y_train_data, y_train_pred
    )
    train_rmse = np.sqrt(mean_squared_error(
        y_train_data, y_train_pred
    ))
    train_r2 = r2_score(y_train_data, y_train_pred)

    val_mae = mean_absolute_error(
        y_val_data, y_val_pred
    )
    val_rmse = np.sqrt(mean_squared_error(
        y_val_data, y_val_pred
    ))
    val_r2 = r2_score(y_val_data, y_val_pred)

    # Get fitted neural network
    fitted_nn = model.named_steps["nn"]

    print("TRAINING")
    print(f"MAE:  {train_mae:.3f} days")
    print(f"RMSE: {train_rmse:.3f} days")
    print(f"R²:   {train_r2:.3f}")

    print("\nVALIDATION")
    print(f"MAE:  {val_mae:.3f} days")
    print(f"RMSE: {val_rmse:.3f} days")
    print(f"R²:   {val_r2:.3f}")

    print("\nTRAINING INFORMATION")
    print(f"Iterations: {fitted_nn.n_iter_}")
    print(f"Final loss: {fitted_nn.loss_:.3f}")

    # 5. Plots
    if plot:
        plt.figure(figsize=(7, 7))

        plt.scatter(y_val_data, y_val_pred)

        plt.plot(
            [y_val_data.min(), y_val_data.max()],
            [y_val_data.min(), y_val_data.max()]
        )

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
        "normalization": normalization
    }

    return model, results
