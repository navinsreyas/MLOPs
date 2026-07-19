import pandas as pd
import numpy as np
import json
import logging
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


BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data' / 'reference'
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
REPORTS_DIR = BASE_DIR / 'reports'

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_DATA_PATH = DATA_DIR / 'train_base.csv'
BASE_MODEL_PATH = MODELS_DIR / 'base_model.json'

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
MLFLOW_TRACKING_URI = "file:" + str(BASE_DIR / "mlruns")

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


def engineer_features(df: pd.DataFrame, drop_date: bool = True) -> pd.DataFrame:
    """
    Apply feature engineering transformations.

    Month is encoded cyclically (sin + cos) rather than as a raw integer 1–12
    because December (12) and January (1) are adjacent in the real world but
    11 units apart numerically. Cyclic encoding preserves the circular topology
    of the calendar. Both sin and cos are required — sin alone is ambiguous
    (months 1 and 5 share the same sine value).

    Raw date is dropped to prevent the model learning spurious year-specific patterns
    that would not generalize to new years.

    Args:
        df: Input DataFrame with a 'date' column.
        drop_date: Whether to drop the raw date after encoding.

    Raises:
        ValueError: If 'date' column is missing.
    """
    if 'date' not in df.columns:
        raise ValueError("Input DataFrame must contain 'date' column")

    df_feat = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(df_feat['date']):
        df_feat['date'] = pd.to_datetime(df_feat['date'])

    month = df_feat['date'].dt.month
    df_feat['month_sin'] = np.sin(2 * np.pi * month / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * month / 12)

    # weekday(): Monday=0, Sunday=6
    df_feat['is_weekend'] = (df_feat['date'].dt.weekday >= 5).astype(int)

    df_feat['school_day_enc'] = (df_feat['school_day'] == 'Y').astype(int)
    df_feat['holiday_enc'] = (df_feat['holiday'] == 'Y').astype(int)

    drop_cols = ['school_day', 'holiday']
    if drop_date:
        drop_cols.append('date')

    df_feat = df_feat.drop(columns=drop_cols, errors='ignore')

    logger.info(f"Feature engineering complete. Features: {list(df_feat.columns)}")
    return df_feat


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

    df_feat = engineer_features(df, drop_date=False)

    val_start = pd.to_datetime(val_start_date)
    train_data = df_feat[df_feat['date'] < val_start].copy().drop(columns=['date'])
    val_data = df_feat[df_feat['date'] >= val_start].copy().drop(columns=['date'])

    logger.info(f"Train: {len(train_data)} samples | Val: {len(val_data)} samples")

    target_col = 'demand'
    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col]
    X_val = val_data.drop(columns=[target_col])
    y_val = val_data[target_col]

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
        'best_iteration': int(model.best_iteration)
    }
    metadata_path = model_path.parent / 'model_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Model metadata saved to {metadata_path}")


def setup_mlflow() -> None:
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
        mlflow.log_artifact(str(MODELS_DIR / 'model_metadata.json'))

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
