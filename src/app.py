import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field


logger = logging.getLogger("uvicorn.error")
DEFAULT_MODEL_URI = "models/production_model"


@asynccontextmanager
async def lifespan(app: FastAPI):
    uri = os.getenv("MODEL_URI", DEFAULT_MODEL_URI)
    app.state.model_uri = uri
    app.state.model = None
    try:
        app.state.model = mlflow.pyfunc.load_model(uri)
    except Exception:
        logger.exception("Impossible de charger le modèle depuis %s", uri)
    else:
        logger.info("Modèle chargé depuis %s", uri)
    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    description="Estime le risque de résiliation d’un client télécom.",
    version="1.0.0",
    lifespan=lifespan,
)


class ClientFeatures(BaseModel):
    anciennete_mois: int = Field(strict=True, ge=0, le=120)
    facture_mensuelle: float = Field(strict=True, gt=0, le=500)
    appels_sav: int = Field(strict=True, ge=0, le=50)
    type_contrat: Literal["Mensuel", "Un_an", "Deux_ans"]


@app.get("/health")
def health_check(request: Request):
    return {
        "status": "ok",
        "model_loaded": request.app.state.model is not None,
        "model_uri": request.app.state.model_uri,
    }


@app.post("/predict")
def predict_churn(client: ClientFeatures, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Modele non disponible")

    features = client.model_dump()
    prediction = int(model.predict(pd.DataFrame([features]))[0])
    return {
        "churn_prediction": prediction,
        "risque": "Eleve" if prediction == 1 else "Faible",
        "donnees_recues": features,
    }
