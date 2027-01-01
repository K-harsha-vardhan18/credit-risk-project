"""The models, cross-validation on training rows, and probability calibration."""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.cleaning import SEED, CreditCleaner
from src.evaluation import score

BASELINE = "Baseline (average rate)"
MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]


def _log_income(X):
    return X.assign(MonthlyIncome=np.log1p(X["MonthlyIncome"]))


def make_model(name, y_train, weighted=False):
    """Build an unfitted model. Settings are those of the original notebook.

    ``weighted=True`` makes missed defaults count more during training. It
    helps hard yes/no predictions but inflates every predicted probability.
    """
    class_weight = "balanced" if weighted else None
    if name == BASELINE:
        return DummyClassifier(strategy="prior")
    if name == "Logistic Regression":
        return make_pipeline(
            FunctionTransformer(_log_income),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight=class_weight),
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight=class_weight,
            random_state=SEED, n_jobs=-1,
        )
    if name == "XGBoost":
        ratio = (y_train == 0).sum() / (y_train == 1).sum()
        return XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            scale_pos_weight=ratio if weighted else 1.0,
            eval_metric="logloss", random_state=SEED, n_jobs=-1,
        )
    raise ValueError(f"unknown model {name!r}")


def cross_validate(X, y, debt_option, weighted=(), models=MODELS, leaky=False,
                   train_share=1.0, n_splits=5):
    """Score models on folds of the training set. One row per fold and model.

    weighted     names of the models to train with class weights
    leaky        True repeats the old mistake: the cleaner also sees the
                 validation fold. Used only to measure what the leak was worth.
    train_share  train on this share of each fold's training rows
    """
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(folds.split(X, y)):
        X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        if train_share < 1:
            X_fit, _, y_fit, _ = train_test_split(
                X_fit, y_fit, train_size=train_share, stratify=y_fit, random_state=SEED
            )
        cleaner = CreditCleaner(debt_option).fit(X if leaky else X_fit)
        X_fit, X_val = cleaner.transform(X_fit), cleaner.transform(X_val)
        for name in models:
            model = make_model(name, y_fit, weighted=name in weighted).fit(X_fit, y_fit)
            p = model.predict_proba(X_val)[:, 1]
            rows.append({"Model": name, "fold": fold, **score(y_val, p)})
    return pd.DataFrame(rows)


CALIBRATORS = {"Platt": "sigmoid", "Isotonic": "isotonic"}


def calibrate(fitted_model, X_cal, y_cal, method):
    """Learn a map from the model's scores to probabilities. The model is frozen."""
    return CalibratedClassifierCV(
        FrozenEstimator(fitted_model), method=CALIBRATORS[method]
    ).fit(X_cal, y_cal)


def choose_calibrator(fitted_model, X_cal, y_cal, n_splits=5):
    """Mean Brier score of each option, by cross-validation inside the calibration set.

    This picks the calibrator before the final test set is opened.
    """
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    scores = {name: [] for name in ["None", *CALIBRATORS]}
    for fit_idx, val_idx in folds.split(X_cal, y_cal):
        X_val, y_val = X_cal.iloc[val_idx], y_cal.iloc[val_idx]
        for name in scores:
            model = fitted_model if name == "None" else calibrate(
                fitted_model, X_cal.iloc[fit_idx], y_cal.iloc[fit_idx], name
            )
            scores[name].append(brier_score_loss(y_val, model.predict_proba(X_val)[:, 1]))
    return pd.Series({name: np.mean(s) for name, s in scores.items()}, name="Brier")
