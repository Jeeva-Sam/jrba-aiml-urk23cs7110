
import pandas as pd
import pytest

import prep


def test_load_raw():
    # AI-assisted (ChatGPT), checked by me.
    df = prep.load_raw("data/customers.csv")
    assert len(df) == 621
    assert df.shape[1] == 13


def test_clean_customers_row_count():
    # AI-assisted (ChatGPT), checked by me.
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert len(cleaned) == 600


def test_clean_customers_churn_values():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert set(cleaned["churned"].unique()) == {0, 1}


def test_clean_customers_missing_tenure():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert cleaned["tenure_months"].isna().sum() == 0
    assert (cleaned["tenure_months"] > 0).all()


def test_clean_customers_missing_speed():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert cleaned["avg_speed_mbps"].isna().sum() == 31


def test_clean_customers_duplicate_ids():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert cleaned["customer_id"].duplicated().sum() == 0


def test_clean_customers_monthly_fee():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert cleaned["monthly_fee"].dtype == "int64"
    assert cleaned["monthly_fee"].min() > 0


def test_clean_customers_count_columns():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)

    columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in columns:
        assert cleaned[column].dtype == "int64"


def test_clean_customers_original_unchanged():
    raw = prep.load_raw("data/customers.csv")
    original = raw.copy(deep=True)

    prep.clean_customers(raw)

    pd.testing.assert_frame_equal(raw, original)


def test_churn_rate_by():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)

    result = prep.churn_rate_by(cleaned, "plan")

    assert set(result.index) == {"Basic", "Plus", "Pro"}
    assert result.between(0, 100).all()


def test_churn_rate_invalid_column():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)

    with pytest.raises(KeyError):
        prep.churn_rate_by(cleaned, "invalid_column")



from tickets import (
    clean_text,
    build_text_model,
    train_and_evaluate,
    top_words,
    predict_ticket
)


def test_ticket_clean_text():
    assert clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"


def test_ticket_model_pipeline():
    model = build_text_model()
    assert "tfidf" in model.named_steps
    assert "nb" in model.named_steps


def test_ticket_training_metrics():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = train_and_evaluate(df)

    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963


def test_ticket_top_words():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = train_and_evaluate(df)

    assert top_words(model, "no_connection", 3) == [
        "internet", "no", "no internet"
    ]


def test_ticket_human_escalation():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = train_and_evaluate(df)

    category, probability = predict_ticket(model, "hello")

    assert category == "needs_human"
    assert 0 <= probability <= 1


from ml_utils import encode_labels


def test_encode_labels_handles_case_and_spaces():
    assert encode_labels(["Yes", " no ", "YES", "No"]) == [
        1, 0, 1, 0
    ]


import numpy as np
from ml_utils import split_and_scale



def test_split_and_scale_fits_training_data_only():
    X = np.arange(80, dtype=float).reshape(40, 2)
    y = np.array([0, 1] * 20)

    # Recreate the expected training split using the same settings.
    from sklearn.model_selection import train_test_split

    expected_X_train, expected_X_test, _, _ = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert np.allclose(scaler.mean_, expected_X_train.mean(axis=0))
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-10)
    assert np.sum(y_test) == 5


from ml_utils import apply_threshold


def test_apply_threshold_includes_equal_threshold():
    assert apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert apply_threshold([0.3, 0.29], threshold=0.3) == [1, 0]


from ml_utils import confusion_counts


def test_confusion_counts():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 0, 1, 1]

    assert confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


from ml_utils import precision_recall


def test_precision_recall_handles_zero_division():
    assert precision_recall([0, 0], [0, 0]) == (0.0, 0.0)
    assert precision_recall([1, 0], [0, 0]) == (0.0, 0.0)

from ml_utils import f1


def test_f1_uses_harmonic_mean():
    assert f1(0.5, 1.0) == 0.667
    assert f1(0.8, 0.444) == 0.571
    assert f1(0.0, 0.0) == 0.0