import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "class"


def build_pipeline(p, num_cols, cat_cols):
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

    if p["model_type"] == "random_forest":
        model = RandomForestClassifier(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            random_state=p["random_state"],
            n_jobs=-1,
        )
    elif p["model_type"] == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=p["gb_n_estimators"],
            learning_rate=p["gb_learning_rate"],
            max_depth=p["gb_max_depth"],
            random_state=p["random_state"],
        )
    elif p["model_type"] == "logistic_regression":
        model = LogisticRegression(C=p["C"], max_iter=1000)
    else:
        raise ValueError(f"Unknown model_type: {p['model_type']}")

    return Pipeline([("preprocess", preprocess), ("model", model)])


def main():
    p = yaml.safe_load(open("params.yaml"))["train"]

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("income-classifier")

    with mlflow.start_run():
        mlflow.log_params(p)

        pipe = build_pipeline(p, num_cols, cat_cols)
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model", input_example=X_train.head(5))
        print(metrics)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(pipe, "models/model.joblib")
    json.dump(metrics, open("metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
