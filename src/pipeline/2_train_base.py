import pandas as pd
import numpy as np
import json
import logging
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import mlflow
import mlflow.xgboost

from src.features import (
    EXCLUDED_FEATURE_REASONS,
    MODEL_FEATURE_NAMES,
    TARGET_COLUMN,
    build_feature_frame,
)
from src.paths import (
    BASE_MODEL_PATH,
    LOGS_DIR,
    MLFLOW_TRACKING_URI,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    REFERENCE_DATA_PATH as TRAIN_DATA_PATH,
    ensure_runtime_directories,
)

ensure_runtime_directories()

# Last 3 months of 2019 held back for validation — model never sees them during training
VALIDATION_START_DATE = '2019-10-01'

XGBOOST_PARAMS = {
    'objective': 'reg:squarederror',
    'max_depth': 6,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'random_state': 42,
    'tree_method': 'hist',
    'eval_metric': 'mae'
}

MLFLOW_EXPERIMENT_NAME = "smart-grid-base-training"
np.random.seed(42)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_and_split_data(
    data_path: Path, val_start_date: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load data and perform a time-based train/validation split.

    Time-based (not random) split is essential — random splitting would
    let future observations into training, inflating validation scores and
    producing a model that cannot generalize to new dates.
    """
    logger.info(f"Loading training data from {data_path}")
    df = pd.read_csv(data_path, parse_dates=['date'])
    logger.info(f"Loaded {len(df)} samples, {df['date'].min()} to {df['date'].max()}")

    df_feat = build_feature_frame(df, include_target=True, include_date=True)

    val_start = pd.to_datetime(val_start_date)
    train_data = df_feat[df_feat['date'] < val_start].copy().drop(columns=['date'])
    val_data = df_feat[df_feat['date'] >= val_start].copy().drop(columns=['date'])

    logger.info(f"Train: {len(train_data)} samples | Val: {len(val_data)} samples")

    X_train = train_data.loc[:, list(MODEL_FEATURE_NAMES)]
    y_train = train_data[TARGET_COLUMN]
    X_val = val_data.loc[:, list(MODEL_FEATURE_NAMES)]
    y_val = val_data[TARGET_COLUMN]

    logger.info(f"Features ({len(X_train.columns)}): {list(X_train.columns)}")
    return X_train, X_val, y_train, y_val


def train_xgboost_model(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    params: Dict
) -> xgb.Booster:
    """Train XGBoost with early stopping on the validation set."""
    logger.info("Training XGBoost model...")

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X_train.columns))
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(X_train.columns))
    evals = [(dtrain, 'train'), (dval, 'validation')]

    evals_result = {}
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=params['n_estimators'],
        evals=evals,
        early_stopping_rounds=20,
        evals_result=evals_result,
        verbose_eval=10
    )

    logger.info(f"Training complete. Best iteration: {model.best_iteration}")
    return model


def evaluate_model(
    model: xgb.Booster, X: pd.DataFrame, y: pd.Series, dataset_name: str = "Dataset"
) -> Dict[str, float]:
    """Evaluate model and return MAE, RMSE, MAPE, R²."""
    dmatrix = xgb.DMatrix(X, feature_names=list(X.columns))
    y_pred = model.predict(dmatrix)

    metrics = {
        'mae': mean_absolute_error(y, y_pred),
        'rmse': np.sqrt(mean_squared_error(y, y_pred)),
        'mape': mean_absolute_percentage_error(y, y_pred) * 100,
        'r2': r2_score(y, y_pred)
    }

    logger.info(f"{dataset_name} -> MAE: {metrics['mae']:,.2f} | RMSE: {metrics['rmse']:,.2f} | "
                f"MAPE: {metrics['mape']:.2f}% | R²: {metrics['r2']:.4f}")
    return metrics


def plot_feature_importance(
    model: xgb.Booster, feature_names: List[str], output_path: Path, top_n: int = 15
) -> None:
    importance_dict = model.get_score(importance_type='gain')
    importance_df = pd.DataFrame([
        {'feature': k, 'importance': v} for k, v in importance_dict.items()
    ]).sort_values('importance', ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
    plt.title('Feature Importance (Gain)', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Feature importance plot saved to {output_path}")


def plot_predictions_vs_actual(
    y_true: pd.Series, y_pred: np.ndarray, output_path: Path, dataset_name: str = "Validation"
) -> None:
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Demand', fontsize=12)
    plt.ylabel('Predicted Demand', fontsize=12)
    plt.title(f'Predictions vs. Actual ({dataset_name})', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Predictions plot saved to {output_path}")


def save_model_artifacts(model: xgb.Booster, feature_names: List[str], model_path: Path) -> None:
    # JSON format is portable and version-control friendly — avoids pickle security risks
    model.save_model(str(model_path))
    logger.info(f"Model saved to {model_path}")

    metadata = {
        'model_version': 'v1.0_baseline',
        'created_at': datetime.now().isoformat(),
        'feature_names': feature_names,
        'n_features': len(feature_names),
        'model_type': 'XGBoost',
        'best_iteration': int(model.best_iteration),
        'target_column': TARGET_COLUMN,
        'excluded_analytical_columns': EXCLUDED_FEATURE_REASONS
    }
    metadata_path = model_path.parent / 'model_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Model metadata saved to {metadata_path}")


def setup_mlflow() -> None:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    logger.info(f"MLflow experiment: {MLFLOW_EXPERIMENT_NAME}")


def log_to_mlflow(
    model: xgb.Booster, params: Dict,
    train_metrics: Dict, val_metrics: Dict,
    feature_names: List[str]
) -> None:
    with mlflow.start_run(run_name="base_model_2015_2019"):
        mlflow.log_params(params)
        mlflow.log_param("validation_start_date", VALIDATION_START_DATE)
        mlflow.log_param("n_features", len(feature_names))

        for name, value in train_metrics.items():
            mlflow.log_metric(f"train_{name}", value)
        for name, value in val_metrics.items():
            mlflow.log_metric(f"val_{name}", value)

        mlflow.xgboost.log_model(model, "model")
        mlflow.log_artifact(str(REPORTS_DIR / 'feature_importance.png'))
        mlflow.log_artifact(str(REPORTS_DIR / 'predictions_vs_actual.png'))
        mlflow.log_artifact(str(MODEL_METADATA_PATH))

        mlflow.set_tag("model_version", "v1.0_baseline")
        mlflow.set_tag("data_period", "2015-2019")
        mlflow.set_tag("status", "production")

        logger.info(f"MLflow run ID: {mlflow.active_run().info.run_id}")


def main():
    logger.info("=" * 60)
    logger.info("STARTING BASE MODEL TRAINING PIPELINE")
    logger.info("=" * 60)

    try:
        setup_mlflow()

        logger.info("[1/6] Loading and splitting data...")
        X_train, X_val, y_train, y_val = load_and_split_data(TRAIN_DATA_PATH, VALIDATION_START_DATE)

        logger.info("[2/6] Training XGBoost model...")
        model = train_xgboost_model(X_train, y_train, X_val, y_val, XGBOOST_PARAMS)

        logger.info("[3/6] Evaluating on training set...")
        train_metrics = evaluate_model(model, X_train, y_train, "Training")

        logger.info("[4/6] Evaluating on validation set...")
        val_metrics = evaluate_model(model, X_val, y_val, "Validation")

        logger.info("[5/6] Generating visualizations...")
        plot_feature_importance(model, list(X_train.columns), REPORTS_DIR / 'feature_importance.png')
        dval = xgb.DMatrix(X_val, feature_names=list(X_train.columns))
        plot_predictions_vs_actual(y_val, model.predict(dval), REPORTS_DIR / 'predictions_vs_actual.png')

        logger.info("[6/6] Saving model and logging to MLflow...")
        save_model_artifacts(model, list(X_train.columns), BASE_MODEL_PATH)
        log_to_mlflow(model, XGBOOST_PARAMS, train_metrics, val_metrics, list(X_train.columns))

        logger.info("BASE MODEL TRAINING COMPLETED SUCCESSFULLY")
        logger.info(f"  Train MAE:  {train_metrics['mae']:,.2f}")
        logger.info(f"  Val   MAE:  {val_metrics['mae']:,.2f}")
        logger.info(f"  Val   R²:   {val_metrics['r2']:.4f}")
        logger.info(f"  Model: {BASE_MODEL_PATH}")

    except Exception as e:
        logger.error(f"TRAINING FAILED: {str(e)}")
        raise


if __name__ == "__main__":
    main()
