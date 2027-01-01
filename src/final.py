"""Train on the training set, calibrate, then score the final test set once.

    python -m src.final

Every choice is made before the test set is used: the DebtRatio option and
class weights in src/config.py, the model by cross-validation on training
rows, and the calibrator by cross-validation on calibration rows.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src import config
from src.cleaning import DEBT_OPTIONS, CreditCleaner, load_data, split_data
from src.evaluation import (
    LOAN_AMOUNT, bootstrap_auc, calibration_chart, interval, score, threshold_table,
)
from src.training import (
    BASELINE, CALIBRATORS, MODELS, calibrate, choose_calibrator, cross_validate, make_model,
)

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.01]  # last one: approve all


def run(df, debt_option, weighted=(), chart_path=None):
    if debt_option not in DEBT_OPTIONS:
        raise SystemExit("Set DEBT_OPTION in src/config.py first (see python -m src.compare).")
    X_train, X_cal, X_test, y_train, y_cal, y_test = split_data(df)

    # 1. Choose the model on training rows
    cv = cross_validate(X_train, y_train, debt_option, weighted)
    cv_auc = cv.groupby("Model")["ROC-AUC"].mean()
    best = cv_auc.idxmax()

    # 2. Fit everything on training rows
    cleaner = CreditCleaner(debt_option).fit(X_train)
    raw_train, raw_test = X_train, X_test
    X_train, X_cal, X_test = (cleaner.transform(X) for X in (X_train, X_cal, X_test))
    fitted = {
        name: make_model(name, y_train, weighted=name in weighted).fit(X_train, y_train)
        for name in [BASELINE, *MODELS]
    }

    # 3. Choose and fit the calibrator on calibration rows
    calibrator_brier = choose_calibrator(fitted[best], X_cal, y_cal)
    chosen = calibrator_brier.idxmin()
    calibrated = {m: calibrate(fitted[best], X_cal, y_cal, m) for m in CALIBRATORS}

    # 4. Open the final test set
    p_test = {name: m.predict_proba(X_test)[:, 1] for name, m in fitted.items()}
    boot = bootstrap_auc(y_test, {m: p_test[m] for m in MODELS})
    models = []
    for name, p in p_test.items():
        low, high = interval(boot[name]) if name in boot else (0.5, 0.5)
        models.append({"Model": name, **score(y_test, p), "AUC low": low, "AUC high": high})
    gaps = []
    for name in MODELS:
        if name != best:
            low, high = interval(boot[best] - boot[name])
            gaps.append({"Comparison": f"{best} minus {name}", "low": low, "high": high})

    versions = {"None": p_test[best]}
    versions |= {m: c.predict_proba(X_test)[:, 1] for m, c in calibrated.items()}
    calibration = [{"Calibration": m, **score(y_test, p)} for m, p in versions.items()]
    for row in calibration:
        row["Expected loss ($)"] = versions[row["Calibration"]].sum() * LOAN_AMOUNT
        row["Actual loss ($)"] = int(y_test.sum()) * LOAN_AMOUNT

    # 5. For comparison only: the old notebook's settings, scored on the same people
    old_cleaner = CreditCleaner(config.OLD_DEBT_OPTION).fit(raw_train)
    old_train, old_test = old_cleaner.transform(raw_train), old_cleaner.transform(raw_test)
    p_old = {}
    for name in MODELS:
        old = make_model(name, y_train, weighted=name in config.OLD_WEIGHTED_MODELS)
        p_old[name] = old.fit(old_train, y_train).predict_proba(old_test)[:, 1]
    old_vs_new = [
        {"Model": name, "Settings": label, **score(y_test, p[name])}
        for name in MODELS for label, p in (("old", p_old), ("new", p_test))
    ]

    if chart_path:
        calibration_chart(
            y_test, (f"Before: {best}, old settings", p_old[best]),
            (f"After: {best}, new settings", versions[chosen]), chart_path,
        )

    return {
        "models": pd.DataFrame(models),
        "auc_gaps": pd.DataFrame(gaps),
        "calibration": pd.DataFrame(calibration),
        "old_vs_new": pd.DataFrame(old_vs_new),
        "thresholds": threshold_table(y_test, versions[chosen], THRESHOLDS),
        "choices": {
            "debt_option": debt_option,
            "weighted_models": list(weighted),
            "model": best,
            "calibrator": chosen,
            "cv_roc_auc": cv_auc.round(5).to_dict(),
            "calibration_set_brier": calibrator_brier.round(6).to_dict(),
            "rows": {"train": len(X_train), "calibration": len(X_cal), "test": len(X_test)},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/cs-training.csv")
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--debt-option", default=config.DEBT_OPTION, choices=DEBT_OPTIONS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pd.set_option("display.width", 220, "display.max_columns", 20)

    results = run(
        load_data(args.data), args.debt_option, config.WEIGHTED_MODELS,
        args.out / "calibration.png",
    )
    (args.out / "choices.json").write_text(json.dumps(results["choices"], indent=2) + "\n")
    print(json.dumps(results["choices"], indent=2))
    for name in ("models", "auc_gaps", "calibration", "old_vs_new", "thresholds"):
        results[name].to_csv(args.out / f"final_{name}.csv", index=False, float_format="%.6g")
        print(f"\n{name}\n{results[name].round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
