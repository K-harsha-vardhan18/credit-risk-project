import pytest

import src.final
from src.cleaning import CreditCleaner, split_data
from src.compare import debt_ratio_evidence
from src.training import calibrate, cross_validate, make_model


def test_cross_validation_cleans_without_the_validation_fold(credit_data, monkeypatch):
    X_train, *_, = split_data(credit_data)
    y_train = credit_data.loc[X_train.index, "SeriousDlqin2yrs"]
    sizes = []
    original = CreditCleaner.fit
    monkeypatch.setattr(
        CreditCleaner, "fit", lambda self, X, y=None: sizes.append(len(X)) or original(self, X, y)
    )
    cross_validate(X_train, y_train, "cap", models=["Logistic Regression"])
    assert sizes == [720] * 5  # four fifths of the 900 training rows


@pytest.mark.parametrize("method", ["Platt", "Isotonic"])
def test_calibration_leaves_the_model_alone(credit_data, method):
    X_train, X_cal, X_test, y_train, y_cal, _ = split_data(credit_data)
    cleaner = CreditCleaner("split").fit(X_train)
    X_train, X_cal, X_test = (cleaner.transform(X) for X in (X_train, X_cal, X_test))
    model = make_model("Logistic Regression", y_train).fit(X_train, y_train)
    before = model.predict_proba(X_test)
    p = calibrate(model, X_cal, y_cal, method).predict_proba(X_test)[:, 1]
    assert (model.predict_proba(X_test) == before).all()
    assert ((p >= 0) & (p <= 1)).all()


def test_evidence_finds_whole_dollars(credit_data):
    table = debt_ratio_evidence(credit_data, credit_data["SeriousDlqin2yrs"])
    assert (table["DebtRatio x (income + 1) is whole"] > 0.99).all()


def test_final_run_end_to_end(credit_data, tmp_path):
    results = src.final.run(credit_data, "split", chart_path=tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 0
    models = results["models"].set_index("Model")
    assert len(models) == 4
    assert models.loc["Baseline (average rate)", "ROC-AUC"] == 0.5
    assert results["choices"]["rows"] == {"train": 900, "calibration": 300, "test": 300}


def test_final_run_needs_a_debt_option(credit_data):
    with pytest.raises(SystemExit):
        src.final.run(credit_data, None)
