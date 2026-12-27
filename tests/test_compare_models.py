import io

import numpy as np
import pandas as pd
import pytest

import compare_models as cm

HEADER = (
    "age,workclass,fnlwgt,education,education-num,marital-status,occupation,"
    "relationship,race,sex,capital-gain,capital-loss,hours-per-week,"
    "native-country,income"
)


def csv(*rows):
    return io.StringIO("\n".join([HEADER, *rows]) + "\n")


def row(income, sex="Male", occupation="Sales"):
    return (
        f"39,Private,1,HS-grad,9,Divorced,{occupation},Unmarried,White,{sex},"
        f"0,0,40,United-States,{income}"
    )


def test_load_merges_labels_with_and_without_a_trailing_period():
    data = cm.load_adult(csv(row("<=50K"), row("<=50K."), row(">50K"), row(">50K.")))
    assert data["income"].tolist() == ["<=50K", "<=50K", ">50K", ">50K"]


def test_load_rejects_an_unexpected_label():
    with pytest.raises(ValueError, match="expected labels"):
        cm.load_adult(csv(row("<=50K"), row(">50K"), row("50K+")))


def test_load_drops_missing_rows_and_unused_columns():
    data = cm.load_adult(csv(row("<=50K"), row(">50K"), row(">50K", occupation="?")))
    assert len(data) == 2
    assert not set(cm.UNUSED_COLUMNS) & set(data.columns)


def test_split_hides_the_label_and_sex_and_keeps_the_class_balance():
    data = cm.load_adult(csv(*[row("<=50K")] * 80, *[row(">50K")] * 20))
    data.index = range(100)
    X_train, X_test, _, y_test = cm.split(data)
    assert not {"income", "sex"} & set(X_train.columns)
    assert not set(X_train.index) & set(X_test.index)
    assert (y_test == cm.HIGH).sum() == 4


def test_score_averages_over_seeds():
    is_high = np.array([False, False, True, True])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    misses_one = np.array([0.1, 0.2, 0.3, 0.9])
    scores = cm.score(is_high, [perfect, misses_one])
    assert scores["recall"].mean() == 0.75
    assert scores["roc_auc"].mean() == 1.0


def test_bootstrap_interval_is_zero_width_for_identical_models(monkeypatch):
    monkeypatch.setattr(cm, "BOOTSTRAP_SAMPLES", 20)
    rng = np.random.default_rng(0)
    is_high = rng.random(200) < 0.3
    same = [rng.random(200)]
    table = pd.DataFrame(
        cm.bootstrap_differences(is_high, dict.fromkeys(cm.CANDIDATES, same), jobs=1)
    )
    assert (table[["low", "high"]] == 0).all(axis=None)


def test_notebook_check_fails_when_logistic_regression_moves():
    published = cm.PUBLISHED_LOGREG["Women"]
    cm.check_reproduces_notebook("Women", 2939, published)
    with pytest.raises(RuntimeError, match="no longer matches"):
        cm.check_reproduces_notebook("Women", 2939, {**published, "recall": 0.5})


def test_subsamples_draw_only_from_the_training_rows():
    X = pd.DataFrame({"a": range(100)}, index=range(1000, 1100))
    y = pd.Series(["<=50K"] * 80 + [">50K"] * 20, index=X.index)
    first, labels = cm.draw_subsample(X, y, seed=0)
    second, _ = cm.draw_subsample(X, y, seed=1)
    assert len(first) == first.index.nunique() == 80
    assert set(first.index) <= set(X.index)
    assert (labels == ">50K").sum() == 16
    assert set(first.index) != set(second.index)


def test_equal_count_removes_a_gain_that_comes_only_from_the_cutoff(monkeypatch):
    monkeypatch.setattr(cm, "BOOTSTRAP_SAMPLES", 20)
    is_high = np.array([True, True, False, False] * 25)
    cautious = np.array([0.8, 0.4, 0.3, 0.1] * 25)
    # The same ranking, shifted so that more rows pass 0.5.
    bold = cautious + 0.15
    result = cm.compare_at_equal_count(is_high, cautious, bold)
    assert (result["logreg_found"], result["boosting_found"]) == (25, 50)
    assert result["logreg_recall_at_boosting_count"] == result["boosting_recall"] == 1.0
    assert result["gain_low"] == result["gain_high"] == 0
