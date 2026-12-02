from contextlib import asynccontextmanager
import json
import logging
import math
import os
from pathlib import Path

from fastapi import FastAPI, Request
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from telco_churn.dataset import file_sha256

logger = logging.getLogger("uvicorn.error")

DEFAULT_SERVING_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "serving"
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
]


class CustomerRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tenure": 12,
                    "MonthlyCharges": 69.9,
                    "TotalCharges": 820.0,
                    "Contract": "Month-to-month",
                    "InternetService": "Fiber optic",
                    "PaymentMethod": "Electronic check",
                }
            ]
        },
    )

    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0, allow_inf_nan=False)
    TotalCharges: float | None = Field(ge=0, allow_inf_nan=False)
    Contract: str = Field(min_length=1)
    InternetService: str = Field(min_length=1)
    PaymentMethod: str = Field(min_length=1)


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    threshold: float
    model_name: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: str
    source_run_id: str


def serving_dir():
    return Path(os.environ.get("TELCO_SERVING_DIR", DEFAULT_SERVING_DIR))


def load_serving_bundle(directory):
    artifact = directory / "pipeline.joblib"
    manifest = directory / "model_info.json"
    for path in (artifact, manifest):
        if not path.is_file():
            raise RuntimeError(f"Serving file not found: {path}")
    info = json.loads(manifest.read_text())
    expected = info.get("pipeline_sha256")
    if expected and file_sha256(artifact) != expected:
        raise RuntimeError(f"{artifact} does not match pipeline_sha256 in {manifest}")
    pipeline = joblib.load(artifact)
    if list(pipeline.feature_names_in_) != FEATURES:
        raise RuntimeError(f"Pipeline features {list(pipeline.feature_names_in_)} != {FEATURES}")
    positive_index = list(pipeline.classes_).index(1)
    return pipeline, info, positive_index


@asynccontextmanager
async def lifespan(app):
    directory = serving_dir()
    try:
        pipeline, info, positive_index = load_serving_bundle(directory)
    except Exception:
        logger.exception("Could not load the serving bundle from %s", directory)
        raise
    app.state.pipeline = pipeline
    app.state.info = info
    app.state.positive_index = positive_index
    logger.info(
        "Loaded %s version %s (run %s) from %s",
        info["registered_model"],
        info["model_version"],
        info["source_run_id"],
        directory,
    )
    yield


app = FastAPI(title="Telco churn API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    info = request.app.state.info
    return HealthResponse(
        status="ok",
        model_name=info["registered_model"],
        model_version=str(info["model_version"]),
        source_run_id=info["source_run_id"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerRequest, request: Request):
    state = request.app.state
    row = customer.model_dump()
    frame = pd.DataFrame([row], columns=FEATURES).astype(
        {
            "tenure": "int64",
            "MonthlyCharges": "float64",
            "TotalCharges": "float64",
            "Contract": "str",
            "InternetService": "str",
            "PaymentMethod": "str",
        }
    )
    probability = float(state.pipeline.predict_proba(frame)[0, state.positive_index])
    if not math.isfinite(probability):
        raise RuntimeError("Model returned a non-finite probability")
    threshold = float(state.info.get("threshold", 0.5))
    return PredictionResponse(
        churn_probability=probability,
        churn_prediction=int(probability >= threshold),
        threshold=threshold,
        model_name=state.info["registered_model"],
        model_version=str(state.info["model_version"]),
    )
