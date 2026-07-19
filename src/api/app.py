import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.features import MODEL_FEATURE_NAMES, build_feature_frame
from src.paths import (
    LOGS_DIR,
    PRODUCTION_METADATA_PATH as METADATA_PATH,
    PRODUCTION_MODEL_PATH,
    ensure_runtime_directories,
)

ensure_runtime_directories()
STARTUP_TIME = time.time()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'predictions.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    """Input schema for a single demand forecast request."""

    date: str = Field(..., description="Date in YYYY-MM-DD format")
    min_temperature: float = Field(..., ge=-50, le=60, description="Min temperature (°C)")
    max_temperature: float = Field(..., ge=-50, le=60, description="Max temperature (°C)")
    solar_exposure: float = Field(..., ge=0, description="Solar exposure")
    rainfall: float = Field(..., ge=0, description="Rainfall (mm)")
    school_day: str = Field(..., description="School day flag (Y/N)")
    holiday: str = Field(..., description="Holiday flag (Y/N)")

    # Market fields are required: serving must never invent prediction-time values.
    RRP: float = Field(..., description="Regional Reference Price")
    RRP_positive: float = Field(..., ge=0, description="Mean positive price")
    RRP_negative: float = Field(..., le=0, description="Mean negative price")
    frac_at_neg_RRP: float = Field(..., ge=0, le=1)

    @field_validator('date')
    @classmethod
    def validate_date(cls, v):
        try:
            datetime.strptime(v, '%Y-%m-%d')
            return v
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format")

    @field_validator('school_day', 'holiday')
    @classmethod
    def validate_binary(cls, v):
        if v not in ['Y', 'N']:
            raise ValueError("Must be 'Y' or 'N'")
        return v

    @model_validator(mode='after')
    def validate_temperature_range(self):
        if self.min_temperature > self.max_temperature:
            raise ValueError("min_temperature must not exceed max_temperature")
        return self

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "date": "2020-05-15",
            "min_temperature": 12.0,
            "max_temperature": 22.0,
            "solar_exposure": 15.0,
            "rainfall": 0.0,
            "school_day": "Y",
            "holiday": "N",
            "RRP": 45.0,
            "RRP_positive": 45.0,
            "RRP_negative": 0.0,
            "frac_at_neg_RRP": 0.0
        }
    })


class PredictionResponse(BaseModel):
    predicted_demand: float
    model_version: str
    timestamp: str
    features_used: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
    timestamp: str


class ModelManager:
    """
    Singleton model manager — loads model once at startup, reused for all requests.

    Loading XGBoost on every request would add ~500ms latency per call. Loading
    once at startup means the overhead is paid only once, regardless of traffic.
    """

    def __init__(self):
        self.model: Optional[xgb.Booster] = None
        self.model_version: Optional[str] = None
        self.loaded_at: Optional[str] = None

        self.feature_names = list(MODEL_FEATURE_NAMES)

    def load_model(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Production model not found: {model_path}")

        logger.info(f"Loading production model from {model_path}")
        self.model = xgb.Booster()
        self.model.load_model(str(model_path))
        if self.model.feature_names != self.feature_names:
            actual = self.model.feature_names
            self.model = None
            raise RuntimeError(
                f"Model feature contract mismatch: expected {self.feature_names}, got {actual}"
            )

        if METADATA_PATH.exists():
            with open(METADATA_PATH, 'r') as f:
                self.model_version = json.load(f).get('model_version', 'unknown')
        else:
            self.model_version = 'v1.0_baseline'

        self.loaded_at = datetime.now().isoformat()
        logger.info(f"Model loaded: {self.model_version} | Features: {len(self.feature_names)}")

    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, features: np.ndarray) -> float:
        if not self.is_loaded():
            raise ValueError("Model not loaded")

        dmatrix = xgb.DMatrix([features], feature_names=self.feature_names)
        prediction = self.model.predict(dmatrix)[0]
        return max(0.0, float(prediction))  # demand cannot be negative


model_manager = ModelManager()


def request_to_feature_array(request: PredictionRequest) -> np.ndarray:
    """Apply the shared production feature contract to one API request."""

    return build_feature_frame(pd.DataFrame([request.model_dump()])).to_numpy(dtype=float)[0]


app = FastAPI(
    title="Smart Grid Demand Forecasting API",
    description="Production MLOps API for electricity demand prediction with automated drift detection and self-healing",
    version="2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


@app.on_event("startup")
async def startup_event():
    """Load once at startup while keeping readiness endpoints available on failure."""
    try:
        model_manager.load_model(PRODUCTION_MODEL_PATH)
        logger.info("[OK] Application startup complete")
    except Exception as e:
        logger.error(f"Startup failed — model could not be loaded: {str(e)}")


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Smart Grid Demand Forecasting API",
        "version": "2.0",
        "endpoints": {
            "predict": "POST /predict",
            "health": "GET /health",
            "docs": "GET /docs"
        }
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """Predict electricity demand from weather and temporal inputs."""
    try:
        if not model_manager.is_loaded():
            raise HTTPException(status_code=503, detail="Model not loaded")

        features = request_to_feature_array(request)

        if len(features) != len(model_manager.feature_names):
            raise HTTPException(
                status_code=500,
                detail=f"Feature count mismatch: expected {len(model_manager.feature_names)}, got {len(features)}"
            )

        prediction = model_manager.predict(features)

        logger.info(f"Prediction: {prediction:.2f} | Date: {request.date} | "
                    f"Temp: {request.min_temperature}-{request.max_temperature}C")

        return PredictionResponse(
            predicted_demand=round(prediction, 2),
            model_version=model_manager.model_version,
            timestamp=datetime.now(timezone.utc).isoformat(),
            features_used=len(features)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """
    Health check for load balancers and container orchestrators.

    Returns 503 if the model is not loaded so traffic is never routed to
    an unready instance.
    """
    if not model_manager.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=model_manager.model_version,
        uptime_seconds=round(time.time() - STARTUP_TIME, 2),
        timestamp=datetime.now(timezone.utc).isoformat()
    )


@app.get("/info", tags=["Info"])
async def info():
    """Return model version, feature list, and load timestamp."""
    if not model_manager.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_version": model_manager.model_version,
        "loaded_at": model_manager.loaded_at,
        "feature_count": len(model_manager.feature_names),
        "feature_names": model_manager.feature_names
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled error: {str(exc)}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
