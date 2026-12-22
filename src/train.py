import json

import joblib
import mlflow
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import *
from src.data import load_data
from src.features import RAW_COLUMNS, build_preprocessor


def models(ratio):
    return {
        "dummy": (DummyClassifier(strategy="prior"), {}),
        "logistic": (LogisticRegression(class_weight="balanced", max_iter=2000),
                     {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}),
        "random_forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED),
                          {"model__n_estimators": [100, 200], "model__max_depth": [4, 6, 8, 10],
                           "model__min_samples_leaf": [1, 5, 10]}),
        "xgboost": (XGBClassifier(scale_pos_weight=ratio, random_state=SEED, n_jobs=1),
                    {"model__n_estimators": [100, 200, 300], "model__max_depth": [2, 3, 4],
                     "model__learning_rate": [0.01, 0.05, 0.1], "model__subsample": [0.8, 1.0]}),
    }


def best_threshold(y, prob):
    thresholds = np.arange(0.05, 0.95, 0.01)
    costs = []
    for t in thresholds:
        _, fp, fn, _ = confusion_matrix(y, prob >= t).ravel()
        costs.append(fn * COST_MISSED_CHURNER + fp * COST_WASTED_OFFER)
    return round(float(thresholds[int(np.argmin(costs))]), 2)


def evaluate(y, prob, t):
    pred = prob >= t
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def main():
    df = load_data()
    X, y = df[RAW_COLUMNS], (df["Churn"] == "Yes").astype(int)
    # 60% train, 20% validation, 20% test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("churn")

    fitted, scores = {}, {}
    for name, (model, params) in models(ratio).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        size = int(np.prod([len(v) for v in params.values()]))
        search = RandomizedSearchCV(pipe, params, n_iter=min(20, size), cv=cv,
                                    scoring="average_precision", n_jobs=2, random_state=SEED)
        with mlflow.start_run(run_name=name):
            search.fit(X_train, y_train)
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("cv_pr_auc", search.best_score_)
        fitted[name], scores[name] = search.best_estimator_, float(search.best_score_)
        log.info("%s CV PR-AUC %.4f", name, search.best_score_)

    best = max(scores, key=scores.get)  # chosen by CV, never by test score
    model = fitted[best]
    threshold = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
    prob = model.predict_proba(X_test)[:, 1]
    report = {"best_model": best, "cv_pr_auc": scores, "threshold": threshold,
              "test": evaluate(y_test, prob, threshold),
              "test_at_0.5": evaluate(y_test, prob, 0.5)}
    background = model.named_steps["prep"].transform(X_train.sample(100, random_state=SEED))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold, "background": background}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    log.info(json.dumps(report))


if __name__ == "__main__":
    main()
