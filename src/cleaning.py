"""Load, split and clean the credit data.

Two kinds of cleaning step are kept apart:

* Fixed rules (clip at 2, flag codes 96/98) use no statistics, so they are
  safe on any row.
* Learned values (means, medians, the scaler, the KNN donors) come from
  ``CreditCleaner.fit`` and must only ever see training rows.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = "SeriousDlqin2yrs"
UTILISATION = "RevolvingUtilizationOfUnsecuredLines"
LATE_COLUMNS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
LATE_CODES = [96, 98]  # placeholder codes, not real counts
UTILISATION_CAP = 2.0
DEBT_RATIO_CAP = 1.0

# Columns used to find borrowers similar to one whose income is missing
KNN_COLUMNS = [
    "age",
    "NumberOfOpenCreditLinesAndLoans",
    UTILISATION,
    "NumberOfDependents",
]

DEBT_OPTIONS = {
    "cap": "(a) cap at 1, as in the old notebook",
    "cap_not_in_knn": "(a2) cap at 1, but not used to impute income",
    "log_flag": "(b) log1p(DebtRatio) + missing-income flag",
    "split": "(c) separate columns with / without income",
    "amount": "(d) capped ratio + log of the rebuilt debt amount",
}


def load_data(path="data/cs-training.csv"):
    """Read the CSV and drop rows with the impossible age of 0.

    Rows are sorted by their contents, so the seeded split gives the same
    result for any copy of the dataset, whatever order its rows are in.
    """
    df = pd.read_csv(path, index_col=0)
    df = df[df["age"] > 0]
    return df.sort_values(sorted(df.columns), ignore_index=True)


def split_data(df, seed=SEED):
    """Stratified 60% train / 20% calibration / 20% final test."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test


def encode_debt(raw, option):
    """Turn DebtRatio into model columns. A fixed rule: nothing is learned.

    "Usable" income means known and above 1. An income of 0 or 1 gives the same
    very large ratios as a missing income.
    """
    ratio, income = raw["DebtRatio"], raw["MonthlyIncome"]
    usable = income > 1  # False when income is missing
    capped = ratio.clip(upper=DEBT_RATIO_CAP)

    if option in ("cap", "cap_not_in_knn"):
        return pd.DataFrame({"DebtRatio": capped})
    if option == "log_flag":  # the flag, MonthlyIncome_missing, is always added
        return pd.DataFrame({"DebtRatio_log": np.log1p(ratio)})
    if option == "split":
        return pd.DataFrame({
            "DebtRatio_with_income": np.log1p(ratio).where(usable, 0.0),
            "DebtAmount_no_income_log": np.log1p(ratio).where(~usable, 0.0),
        })
    if option == "amount":
        # The column behaves like dollars / (income + 1), so this undoes it.
        dollars = ratio * (income.fillna(0) + 1)
        return pd.DataFrame({
            "DebtRatio_with_income": capped.where(usable, 0.0),
            "DebtAmount_log": np.log1p(dollars),
        })
    raise ValueError(f"debt_option must be one of {list(DEBT_OPTIONS)}, got {option!r}")


class CreditCleaner(TransformerMixin, BaseEstimator):
    """Learn imputation values on the rows given to ``fit``, then apply them."""

    def __init__(self, debt_option="cap", n_neighbors=5):
        self.debt_option = debt_option
        self.n_neighbors = n_neighbors

    def _knn_input(self, X):
        cols = X[KNN_COLUMNS].astype(float)
        cols["NumberOfDependents"] = cols["NumberOfDependents"].fillna(self.dependents_mean_)
        if self.debt_option == "cap":  # the old notebook used the capped ratio here
            cols["DebtRatio"] = X["DebtRatio"].clip(upper=DEBT_RATIO_CAP)
        return cols

    def fit(self, X, y=None):
        self.dependents_mean_ = X["NumberOfDependents"].mean()
        self.late_medians_ = {
            c: X.loc[~X[c].isin(LATE_CODES), c].median() for c in LATE_COLUMNS
        }
        knn_input = self._knn_input(X)
        self.scaler_ = StandardScaler().fit(knn_input)
        # Same answer as KNNImputer when income is the only gap, but much faster
        known = X["MonthlyIncome"].notna()
        self.income_knn_ = KNeighborsRegressor(n_neighbors=self.n_neighbors)
        self.income_knn_.fit(
            self.scaler_.transform(knn_input[known]), X.loc[known, "MonthlyIncome"]
        )
        return self

    def transform(self, X):
        out = X.drop(columns=["DebtRatio"]).copy()

        # Fixed rules: flags are taken from the raw values
        out["MonthlyIncome_missing"] = X["MonthlyIncome"].isna().astype(int)
        out["had_late_placeholder"] = X[LATE_COLUMNS[-1]].isin(LATE_CODES).astype(int)
        out["had_extreme_utilization"] = (X[UTILISATION] > 1).astype(int)
        out[UTILISATION] = X[UTILISATION].clip(upper=UTILISATION_CAP)
        out = out.join(encode_debt(X, self.debt_option))

        # Learned values: all come from fit
        out["NumberOfDependents"] = X["NumberOfDependents"].fillna(self.dependents_mean_)
        for c in LATE_COLUMNS:
            out[c] = X[c].mask(X[c].isin(LATE_CODES), self.late_medians_[c])
        out["MonthlyIncome"] = self._impute_income(X)
        return out

    def _impute_income(self, X):
        income = X["MonthlyIncome"].astype(float).copy()
        missing = income.isna()
        if missing.any():
            knn_input = self._knn_input(X[missing])
            income[missing] = self.income_knn_.predict(self.scaler_.transform(knn_input))
        return income
