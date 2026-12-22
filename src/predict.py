from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import MODEL_PATH
from src.features import RAW_COLUMNS


@lru_cache
def load():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["pipeline"].named_steps["model"]
    if hasattr(model, "coef_"):
        bundle["explainer"] = shap.LinearExplainer(model, bundle["background"])
    else:
        bundle["explainer"] = shap.TreeExplainer(model)
    return bundle


def risk_level(p, threshold):
    if p >= max(0.7, threshold):
        return "High"
    return "Medium" if p >= threshold else "Low"


def predict(rows: list, explain: bool = False) -> list:
    bundle = load()
    pipe, t = bundle["pipeline"], bundle["threshold"]
    X = pd.DataFrame(rows)[RAW_COLUMNS]
    probs = pipe.predict_proba(X)[:, 1]
    out = [{"probability": round(float(p), 4), "will_churn": bool(p >= t),
            "risk": risk_level(p, t)} for p in probs]
    if explain:
        prep = pipe.named_steps["prep"]
        values = bundle["explainer"].shap_values(prep.transform(X))
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        names = prep.named_steps["columns"].get_feature_names_out()
        for i, row in enumerate(out):
            top = np.argsort(np.abs(values[i]))[::-1][:6]
            row["reasons"] = [{"feature": names[j].split("__")[1], "impact": round(float(values[i][j]), 3)} for j in top]
    return out
