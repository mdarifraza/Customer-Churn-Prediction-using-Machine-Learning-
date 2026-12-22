from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import log
from src.predict import load, predict
from src.rag import advise

YesNo = Literal["Yes", "No"]
Net = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Net
    OnlineBackup: Net
    DeviceProtection: Net
    TechSupport: Net
    StreamingTV: Net
    StreamingMovies: Net
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    tenure: int = Field(ge=0, le=100)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


app = FastAPI(title="Churn API")


@app.get("/health")
def health():
    load()
    return {"status": "ok"}


@app.post("/predict")
def predict_one(customer: Customer):
    result = predict([customer.model_dump()], explain=True)[0]
    log.info("prediction risk=%s", result["risk"])
    return result


@app.post("/predict-batch")
def predict_batch(customers: list[Customer]):
    if not customers:
        return []
    return predict([c.model_dump() for c in customers])


class AdviceRequest(BaseModel):
    customer: Customer
    question: str = Field(default="", max_length=300)


@app.post("/advice")
def advice(req: AdviceRequest):
    customer = req.customer.model_dump()
    prediction = predict([customer], explain=True)[0]
    return {"prediction": prediction, **advise(prediction, customer, req.question)}
