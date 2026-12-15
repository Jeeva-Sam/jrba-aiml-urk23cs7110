
import os
import sys
import json

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# AI-assisted (ChatGPT), checked by me.

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """Split data into training and testing sets."""
    # AI-assisted (ChatGPT), checked by me.
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a preprocessing and model pipeline."""
    # AI-assisted (ChatGPT), checked by me.

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def evaluate(pipe, X_test, y_test):
    """Evaluate a trained model."""
    # AI-assisted (ChatGPT), checked by me.

    predictions = pipe.predict(X_test)

    return {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "precision": round(
            precision_score(
                y_test, predictions, zero_division=0
            ), 3
        ),
        "recall": round(
            recall_score(
                y_test, predictions, zero_division=0
            ), 3
        ),
        "f1": round(
            f1_score(
                y_test, predictions, zero_division=0
            ), 3
        ),
        "confusion": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
    }


def group_report(y_true, y_pred, groups):
    """Report model performance separately for each group."""
    # AI-assisted (ChatGPT), checked by me.

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group_name, group_data in data.groupby("group"):
        actual = group_data["actual"]
        predicted = group_data["predicted"]

        actual_churners = (actual == 1).sum()

        if actual_churners == 0:
            group_recall = 0.0
        else:
            group_recall = (
                ((actual == 1) & (predicted == 1)).sum()
                / actual_churners
            )

        rows.append({
            "group": group_name,
            "customers": len(group_data),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(
                predicted.mean() * 100, 1
            ),
            "recall": round(group_recall, 3)
        })

    return pd.DataFrame(rows).set_index("group").sort_index()


def main(argv=None):
    """Train, compare and evaluate churn models."""
    # AI-assisted (ChatGPT), checked by me.

    if argv is None:
        argv = sys.argv[1:]

    input_path = (
        argv[0] if len(argv) > 0
        else "out/customers_clean.csv"
    )

    df = pd.read_csv(input_path)

    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    fitted_models = {}

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("\nModel comparison:")

    for name, classifier in models.items():
        pipe = build_pipeline(classifier)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(pipe, X_test, y_test)
        fitted_models[name] = pipe

        print(name, results[name])

    # Five-fold cross-validation using training rows only.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        build_pipeline(
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        ),
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        "\nLogistic balanced 5-fold CV F1:",
        f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )

    # Deliberate leakage experiment.
    leakage_features = FEATURES + ["final_bill_raised"]
    X_train_leak, X_test_leak, y_train_leak, y_test_leak = (
        train_test_split(
            df[leakage_features],
            df[TARGET],
            test_size=0.25,
            stratify=df[TARGET],
            random_state=42
        )
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    results["leakage"] = evaluate(
        leakage_pipe,
        X_test_leak,
        y_test_leak
    )

    print("\nLeakage experiment:")
    print("leakage", results["leakage"])

    # Fairness report for logistic_balanced.
    balanced_predictions = fitted_models[
        "logistic_balanced"
    ].predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    fairness = group_report(
        y_test,
        balanced_predictions,
        groups
    )

    print("\nFairness report:")
    print(fairness)

    # Save all five model results.
    os.makedirs("out", exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nSaved results to out/metrics.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
