import numpy as np
import pandas as pd
import pytest
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from src.cleaning import (
    DEBT_OPTIONS, KNN_COLUMNS, LATE_CODES, LATE_COLUMNS, TARGET, UTILISATION,
    CreditCleaner, encode_debt, load_data, split_data,
)


@pytest.fixture(scope="module")
def parts(credit_data):
    return split_data(credit_data[credit_data["age"] > 0])


def test_split_is_60_20_20_stratified_and_disjoint(parts):
    X_train, X_cal, X_test, y_train, y_cal, y_test = parts
    n = len(X_train) + len(X_cal) + len(X_test)
    assert [round(len(p) / n, 2) for p in (X_train, X_cal, X_test)] == [0.6, 0.2, 0.2]
    assert len(set(X_train.index) | set(X_cal.index) | set(X_test.index)) == n
    assert y_cal.mean() == pytest.approx(y_train.mean(), abs=0.01)
    assert y_test.mean() == pytest.approx(y_train.mean(), abs=0.01)
    assert TARGET not in X_train


@pytest.mark.parametrize("option", DEBT_OPTIONS)
def test_imputation_values_come_from_training_rows_only(parts, option):
    """Give train and test very different values. Only train may shape the fill-ins."""
    X_train, _, X_test, *_ = parts
    X_test = X_test.copy()
    X_test["NumberOfDependents"] = X_test["NumberOfDependents"] + 1000
    X_test["MonthlyIncome"] = X_test["MonthlyIncome"] + 1e9
    X_test[LATE_COLUMNS] = X_test[LATE_COLUMNS].mask(~X_test[LATE_COLUMNS].isin(LATE_CODES), 50)

    cleaner = CreditCleaner(option).fit(X_train)
    out = cleaner.transform(X_test)

    no_dependents = X_test["NumberOfDependents"].isna()
    assert no_dependents.any()
    np.testing.assert_allclose(
        out.loc[no_dependents, "NumberOfDependents"], X_train["NumberOfDependents"].mean()
    )

    # KNN averages real training incomes, so it can't go above the largest one
    no_income = X_test["MonthlyIncome"].isna()
    assert no_income.any()
    assert out.loc[no_income, "MonthlyIncome"].max() <= X_train["MonthlyIncome"].max() + 1e-6

    for c in LATE_COLUMNS:
        coded = X_test[c].isin(LATE_CODES)
        assert coded.any()
        assert (out.loc[coded, c] == X_train.loc[~X_train[c].isin(LATE_CODES), c].median()).all()


def test_income_imputation_matches_sklearn_knn_imputer(parts):
    X_train, *_ = parts
    cols = X_train[KNN_COLUMNS + ["MonthlyIncome"]].astype(float)
    cols["NumberOfDependents"] = cols["NumberOfDependents"].fillna(cols["NumberOfDependents"].mean())
    scaler = StandardScaler()
    filled = KNNImputer(n_neighbors=5).fit_transform(scaler.fit_transform(cols))
    expected = scaler.inverse_transform(filled)[:, -1]
    out = CreditCleaner("split").fit_transform(X_train)
    np.testing.assert_allclose(out["MonthlyIncome"], expected, atol=1e-6)


def test_a_row_is_cleaned_the_same_alone_or_in_a_batch(parts):
    X_train, _, X_test, *_ = parts
    cleaner = CreditCleaner("split").fit(X_train)
    row = X_test[X_test["MonthlyIncome"].isna()].iloc[[0]]
    pd.testing.assert_frame_equal(
        cleaner.transform(row), cleaner.transform(X_test).loc[row.index]
    )


@pytest.mark.parametrize("option", DEBT_OPTIONS)
def test_clean_output_has_no_gaps_codes_or_extremes(parts, option):
    X_train, *_ = parts
    before = X_train.copy()
    out = CreditCleaner(option).fit_transform(X_train)
    assert not out.isna().any().any()
    assert not out[LATE_COLUMNS].isin(LATE_CODES).any().any()
    assert out[UTILISATION].max() <= 2
    assert out.index.equals(X_train.index)
    pd.testing.assert_frame_equal(X_train, before)  # input is not modified


def test_debt_encoding():
    # Debt of $300 with income 599, missing, and 0
    raw = pd.DataFrame({"DebtRatio": [0.5, 300.0, 300.0], "MonthlyIncome": [599.0, np.nan, 0.0]})
    assert encode_debt(raw, "cap")["DebtRatio"].tolist() == [0.5, 1, 1]
    split = np.expm1(encode_debt(raw, "split"))
    np.testing.assert_allclose(split["DebtRatio_with_income"], [0.5, 0, 0])
    np.testing.assert_allclose(split["DebtAmount_no_income_log"], [0, 300, 300])
    amount = np.expm1(encode_debt(raw, "amount")["DebtAmount_log"])
    np.testing.assert_allclose(amount, [300, 300, 300])
    with pytest.raises(ValueError):
        encode_debt(raw, "typo")


def test_load_drops_age_zero(credit_data, tmp_path):
    credit_data.to_csv(tmp_path / "d.csv")
    df = load_data(tmp_path / "d.csv")
    assert len(df) == len(credit_data) - 1
    assert df["age"].min() > 0


def test_row_order_in_the_file_does_not_matter(credit_data, tmp_path):
    credit_data.to_csv(tmp_path / "a.csv")
    credit_data.sample(frac=1, random_state=1).to_csv(tmp_path / "b.csv")
    a, b = (split_data(load_data(tmp_path / name)) for name in ("a.csv", "b.csv"))
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[2], b[2])
