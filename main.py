from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from train import predict

app = FastAPI()


class CustomerRequest(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/health")
def health():
    return {"status": "OK"}


@app.post("/predict")
def predict_churn(request: CustomerRequest):
    try:
        return predict(request.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))