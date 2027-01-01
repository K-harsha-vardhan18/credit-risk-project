"""A small invented dataset with the same columns and quirks as the real file.

Scores on it mean nothing. It only lets the code run without the Kaggle data.
    python -m tests.made_up_data out.csv
"""

import sys

import numpy as np
import pandas as pd

from src.cleaning import LATE_COLUMNS, TARGET, UTILISATION


def make_credit_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(8.6, 0.6, n).round()
    income[rng.random(n) < 0.02] = 0
    income[rng.random(n) < 0.20] = np.nan
    debt = rng.lognormal(7.2, 1.0, n).round()

    late = {c: rng.poisson(0.3, n) for c in LATE_COLUMNS}
    coded = rng.random(n) < 0.01
    for c in LATE_COLUMNS:
        late[c][coded] = 98

    utilisation = rng.beta(0.6, 1.4, n)
    extreme = rng.random(n) < 0.02
    utilisation[extreme] = rng.uniform(1, 5000, extreme.sum())

    real_late = np.where(coded, 3, late[LATE_COLUMNS[-1]])
    score = -3.3 + 1.2 * real_late + 1.5 * np.minimum(utilisation, 2)
    dependents = rng.poisson(0.8, n).astype(float)
    dependents[rng.random(n) < 0.03] = np.nan

    df = pd.DataFrame({
        TARGET: (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int),
        UTILISATION: utilisation,
        "age": rng.integers(21, 90, n),
        LATE_COLUMNS[0]: late[LATE_COLUMNS[0]],
        "DebtRatio": debt / (np.nan_to_num(income) + 1),
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": rng.poisson(8, n),
        LATE_COLUMNS[2]: late[LATE_COLUMNS[2]],
        "NumberRealEstateLoansOrLines": rng.poisson(1, n),
        LATE_COLUMNS[1]: late[LATE_COLUMNS[1]],
        "NumberOfDependents": dependents,
    }, index=pd.RangeIndex(1, n + 1))
    df.iloc[0, df.columns.get_loc("age")] = 0  # one impossible age, as in the real file
    return df


if __name__ == "__main__":
    make_credit_data().to_csv(sys.argv[1])
