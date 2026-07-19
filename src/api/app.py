import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator


BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
PRODUCTION_MODEL_PATH = MODELS_DIR / 'production_model.json'
METADATA_PATH = MODELS_DIR / 'production_metadata.json'

LOGS_DIR.mkdir(parents=True, exist_ok=True)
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

    # Pricing features are optional — downstream systems may not have real-time prices
    RRP: Optional[float] = Field(default=50.0, description="Reserve Reliability Price")
    demand_pos_RRP: Optional[float] = Field(default=100000.0)
    RRP_positive: Optional[float] = Field(default=50.0)
    demand_neg_RRP: Optional[float] = Field(default=0.0)
    RRP_negative: Optional[float] = Field(default=0.0)
    frac_at_neg_RRP: Optional[float] = Field(default=0.0, ge=0, le=1)

    @validator('date')
    def validate_date(cls, v):
        try:
            datetime.strptime(v, '%Y-%m-%d')
            return v
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format")

    @validator('school_day', 'holiday')
    def validate_binary(cls, v):
        if v not in ['Y', 'N']:
            raise ValueError("Must be 'Y' or 'N'")
        return v

    class Config:
        schema_extra = {
            "example": {
                "date": "2020-05-15",
                "min_temperature": 12.0,
                "max_temperature": 22.0,
                "solar_exposure": 15.0,
                "rainfall": 0.0,
                "school_day": "Y",
                "holiday": "N"
            }
        }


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

        # Feature order must exactly match the training script — XGBoost is order-sensitive
        self.feature_names = [
            'RRP', 'demand_pos_RRP', 'RRP_positive', 'demand_neg_RRP',
            'RRP_negative', 'frac_at_neg_RRP', 'min_temperature',
            'max_temperature', 'solar_exposure', 'rainfall',
            'month_sin', 'month_cos', 'is_weekend',
            'school_day_enc', 'holiday_enc'
        ]

    def load_model(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Production model not found: {model_path}")

        logger.info(f"Loading production model from {model_path}")
        self.model = xgb.Booster()
        self.model.load_model(str(model_path))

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


def engineer_features(request: PredictionRequest) -> np.ndarray:
    """
    Apply identical feature engineering to the serving request as was applied during training.

    Feature order is enforced explicitly — if this order ever diverges from
    the training script, predictions will be silently wrong.
    """
    date_obj = datetime.strptime(request.date, '%Y-%m-%d')
    month = date_obj.month
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    is_weekend = 1 if date_obj.weekday() >= 5 else 0
    school_day_enc = 1 if request.school_day == 'Y' else 0
    holiday_enc = 1 if request.holiday == 'Y' else 0

    return np.array([
        request.RRP, request.demand_pos_RRP, request.RRP_positive,
        request.demand_neg_RRP, request.RRP_negative, request.frac_at_neg_RRP,
        request.min_temperature, request.max_temperature,
        request.solar_exposure, request.rainfall,
        month_sin, month_cos, is_weekend, school_day_enc, holiday_enc
    ])


app = FastAPI(
    title="Smart Grid Demand Forecasting API",
    description="Production MLOps API for electricity demand prediction with automated drift detection and self-healing",
    version="2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


@app.on_event("startup")
async def startup_event():
    """Load model once at startup — fail fast if the model file is missing."""
    try:
        model_manager.load_model(PRODUCTION_MODEL_PATH)
        logger.info("[OK] Application startup complete")
    except Exception as e:
        logger.error(f"Startup failed — model could not be loaded: {str(e)}")
        raise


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

        features = engineer_features(request)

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
            timestamp=datetime.utcnow().isoformat() + "Z",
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
        timestamp=datetime.utcnow().isoformat() + "Z"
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
    return {"detail": "Internal server error", "error": str(exc)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
