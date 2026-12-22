import pandas as pd
from src.config import DATA_PATH, log


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # TotalCharges is text and blank for brand new customers (tenure 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df.drop_duplicates(subset="customerID")


def validate(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Dataset is empty")
    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Churn must be Yes or No")
    if (df["tenure"] < 0).any() or (df["MonthlyCharges"] < 0).any():
        raise ValueError("Negative tenure or charges found")


def load_data() -> pd.DataFrame:
    df = clean(pd.read_csv(DATA_PATH))
    validate(df)
    log.info("Loaded %d rows", len(df))
    return df
