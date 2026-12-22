import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "AvgCharge", "NumServices"]
CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
               "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
               "Contract", "PaperlessBilling", "PaymentMethod"]
RAW_COLUMNS = CATEGORICAL + ["tenure", "MonthlyCharges", "TotalCharges"]
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(X):
    X = X.copy()
    X["AvgCharge"] = X["TotalCharges"] / np.maximum(X["tenure"], 1)
    X["NumServices"] = (X[SERVICES] == "Yes").sum(axis=1)
    return X


def build_preprocessor() -> Pipeline:
    # Yeo-Johnson reduces skew, then we scale. Fitted on training data only.
    numeric = Pipeline([("power", PowerTransformer(standardize=False)),
                        ("scale", StandardScaler())])
    columns = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                              sparse_output=False), CATEGORICAL)])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("columns", columns)])
