"""Evidence for the modelling choices, from training rows only.

    python -m src.compare

Writes results/debt_ratio_evidence.csv, results/debt_ratio_options.csv and,
once a DebtRatio option is set in src/config.py, results/what_changed.csv.
The calibration and final test rows are never looked at.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.cleaning import DEBT_OPTIONS, load_data, split_data
from src.training import MODELS, cross_validate

METRICS = ["ROC-AUC", "PR-AUC", "Brier", "ECE"]
OLD_WEIGHTED = ("Random Forest", "XGBoost")


def debt_ratio_evidence(X, y):
    """Does DebtRatio hold whole dollars when income is missing, 0 or 1?

    If DebtRatio = dollars / (income + 1), then DebtRatio * (income + 1) is a
    whole number for everyone, and with no income DebtRatio is the dollar amount.
    """
    income, ratio = X["MonthlyIncome"], X["DebtRatio"]
    group = pd.Series(
        np.select([income.isna(), income <= 1], ["missing", "0 or 1"], "above 1"), X.index
    )
    rebuilt = ratio * (income.fillna(0) + 1)
    # Allow for rounding of DebtRatio in the file. By chance 2% of rows would pass.
    near_whole = (rebuilt - rebuilt.round()).abs() < 0.01
    return pd.DataFrame({
        "Rows": ratio.groupby(group).size(),
        "Median DebtRatio": ratio.groupby(group).median(),
        "DebtRatio above 1": (ratio > 1).groupby(group).mean(),
        "DebtRatio is a whole number": (ratio == ratio.round()).groupby(group).mean(),
        "DebtRatio x (income + 1) is whole": near_whole.groupby(group).mean(),
        "Median rebuilt dollars": rebuilt.groupby(group).median(),
        "Default rate": y.groupby(group).mean(),
    }).rename_axis("Monthly income").reindex(["above 1", "0 or 1", "missing"]).reset_index()


def compare_debt_options(X, y):
    """Mean score per option and model, and the paired difference from option (a)."""
    runs = {o: cross_validate(X, y, o, config.WEIGHTED_MODELS) for o in DEBT_OPTIONS}
    rows = []
    for option, run in runs.items():
        for model in MODELS:
            new = run[run["Model"] == model].set_index("fold")[METRICS]
            old = runs["cap"].query("Model == @model").set_index("fold")[METRICS]
            gain = new["ROC-AUC"] - old["ROC-AUC"]
            rows.append({
                "Option": DEBT_OPTIONS[option], "Model": model, **new.mean(),
                "ROC-AUC gain over (a)": gain.mean(),
                "Folds better than (a)": int((gain > 0).sum()),
            })
    return pd.DataFrame(rows)


def what_changed(X, y, debt_option):
    """Apply the fixes one at a time, so each one's effect can be seen."""
    steps = [
        ("Old method: leaky cleaning, capped ratio, trees weighted",
         dict(debt_option="cap", weighted=OLD_WEIGHTED, leaky=True)),
        ("+ clean using training rows only",
         dict(debt_option="cap", weighted=OLD_WEIGHTED)),
        ("+ new DebtRatio columns",
         dict(debt_option=debt_option, weighted=OLD_WEIGHTED)),
        ("+ no class weights",
         dict(debt_option=debt_option, weighted=config.WEIGHTED_MODELS)),
        ("+ 25% fewer training rows (80% of data down to 60%)",
         dict(debt_option=debt_option, weighted=config.WEIGHTED_MODELS, train_share=0.75)),
    ]
    tables = []
    for label, settings in steps:
        means = cross_validate(X, y, **settings).groupby("Model")[METRICS].mean().reset_index()
        tables.append(means.assign(Step=label)[["Step", "Model", *METRICS]])
    return pd.concat(tables, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/cs-training.csv")
    parser.add_argument("--out", default="results", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60)

    X_train, _, _, y_train, _, _ = split_data(load_data(args.data))

    def save(table, name):
        table.to_csv(args.out / name, index=False, float_format="%.6g")
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")

    save(debt_ratio_evidence(X_train, y_train), "debt_ratio_evidence.csv")
    save(compare_debt_options(X_train, y_train), "debt_ratio_options.csv")
    if config.DEBT_OPTION:
        save(what_changed(X_train, y_train, config.DEBT_OPTION), "what_changed.csv")
    else:
        print("\nPick a DebtRatio option and set DEBT_OPTION in src/config.py.")


if __name__ == "__main__":
    main()
