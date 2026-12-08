# import the dependencies
from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path

import joblib
import pandas as pd



# locate and load the trained pipeline
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "titanic_pipeline.pkl"

model = joblib.load(MODEL_PATH)



# create the FastAPI application
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="An API that predicts Titanic Passenger Survival",
    version="1.0"
)



# define the expected passenger information
class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int =  Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Cabin: str | None  = None
    Embarked: str | None = None



# API homepage  /  Health check
@app.get("/")
def home():
    return {
        "message": "Titanic Survival prediction API is running."
    }





# prediction endpoint
@app.post("/predict")
def predict_survival(passenger: Passenger):

    # convert incoming passenger data into a dataframe
    passenger_data = pd.DataFrame([passenger.model_dump()])

    # generate a prediction
    prediction =  int(model.predict(passenger_data)[0])


    # convert prediction into a readable result
    result  =  "Survived" if prediction ==  1 else "Did not survive"


    return {
        "prediction": prediction,
        "result": result
    }