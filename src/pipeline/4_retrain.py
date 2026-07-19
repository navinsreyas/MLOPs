import pandas as pd
import numpy as np
import json
import logging
import matplotlib.pyplot as plt
import shutil
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import mlflow.xgboost


BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data' / 'current'
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
REPORTS_DIR = BASE_DIR / 'reports'

CURRENT_DATA_PATH = DATA_DIR / 'production_stream.csv'
BASE_MODEL_PATH = MODELS_DIR / 'base_model.json'
PRODUCTION_MODEL_PATH = MODELS_DIR / 'production_model.json'
CHILD_MODEL_PATH = MODELS_DIR / 'child_model.json'
DRIFT_STATUS_PATH = BASE_DIR / 'drift_status.json'

# Q1 2020 used for fine-tuning, April for validation, May+ as unbiased hold-out
FINETUNE_END_DATE = '2020-03-31'
VALIDATION_END_DATE = '2020-04-30'

# Conservative LR prevents catastrophic forgetting — preserves 5 years of pre-COVID learning
FINETUNE_PARAMS = {
    'objective': 'reg:squarederror',
    'max_depth': 6,
    'learning_rate': 0.01,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'min_child_weight': 3,
    'random_state': 42,
    'tree_method': 'hist',
    'eval_metric': 'mae'
}

FINETUNE_NUM_BOOST_ROUND = 50

# 5% threshold avoids deploying marginal improvements that may be sampling noise
IMPROVEMENT_THRESHOLD = 5.0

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
    """Apply identical feature engineering as the training script."""
    df_feat = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(df_feat['date']):
        df_feat['date'] = pd.to_datetime(df_feat['date'])

    month = df_feat['date'].dt.month
    df_feat['month_sin'] = np.sin(2 * np.pi * month / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * month / 12)
    df_feat['is_weekend'] = (df_feat['date'].dt.weekday >= 5).astype(int)
    df_feat['school_day_enc'] = (df_feat['school_day'] == 'Y').astype(int)
    df_feat['holiday_enc'] = (df_feat['holiday'] == 'Y').astype(int)

    drop_cols = ['school_day', 'holiday']
    if drop_date:
        drop_cols.append('date')

    return df_feat.drop(columns=drop_cols, errors='ignore')


def check_drift_status() -> bool:
    """Read drift_status.json and return whether retraining is required."""
    if not DRIFT_STATUS_PATH.exists():
        logger.warning(f"Drift status file not found at {DRIFT_STATUS_PATH} — assuming retraining required")
        return True

    with open(DRIFT_STATUS_PATH, 'r') as f:
        drift_status = json.load(f)

    retrain_required = drift_status.get('retrain_required', False)
    logger.info(f"Drift severity: {drift_status.get('severity', 'UNKNOWN')} | Retrain required: {retrain_required}")
    return retrain_required


def load_2020_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load 2020 data and split into three non-overlapping time windows.

    Fine-tune (Q1): adapts model to COVID patterns
    Validation (April): monitors fine-tuning progress, triggers early stopping
    Hold-out (May+): untouched — used only for final parent vs child comparison
    """
    logger.info(f"Loading 2020 data from {CURRENT_DATA_PATH}")
    df = pd.read_csv(CURRENT_DATA_PATH, parse_dates=['date'])
    logger.info(f"Loaded {len(df)} samples ({df['date'].min()} to {df['date'].max()})")

    df_feat = engineer_features(df, drop_date=False)

    finetune_df = df_feat[df_feat['date'] <= FINETUNE_END_DATE].copy().drop(columns=['date'])
    validation_df = df_feat[
        (df_feat['date'] > FINETUNE_END_DATE) & (df_feat['date'] <= VALIDATION_END_DATE)
    ].copy().drop(columns=['date'])
    holdout_df = df_feat[df_feat['date'] > VALIDATION_END_DATE].copy().drop(columns=['date'])

    logger.info(f"Fine-tune: {len(finetune_df)} | Validation: {len(validation_df)} | Hold-out: {len(holdout_df)}")
    return finetune_df, validation_df, holdout_df


def load_base_model() -> xgb.Booster:
    """Load the pre-trained base model from disk."""
    if not BASE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Base model not found: {BASE_MODEL_PATH}")

    logger.info(f"Loading base model from {BASE_MODEL_PATH}")
    base_model = xgb.Booster()
    base_model.load_model(str(BASE_MODEL_PATH))
    return base_model


def finetune_model(
    base_model: xgb.Booster,
    finetune_df: pd.DataFrame,
    validation_df: pd.DataFrame
) -> xgb.Booster:
    """
    Fine-tune the base model on Q1 2020 via XGBoost warm-start (transfer learning).

    The xgb_model parameter continues training from existing tree weights rather
    than starting from scratch. This preserves 5 years of pre-COVID demand patterns
    while adapting to COVID-era distribution shifts with just 90 days of data.
    """
    logger.info("Starting transfer learning fine-tuning...")

    target_col = 'demand'
    X_finetune = finetune_df.drop(columns=[target_col])
    y_finetune = finetune_df[target_col]
    X_val = validation_df.drop(columns=[target_col])
    y_val = validation_df[target_col]

    dtrain = xgb.DMatrix(X_finetune, label=y_finetune, feature_names=list(X_finetune.columns))
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(X_finetune.columns))
    evals = [(dtrain, 'finetune'), (dval, 'validation')]

    evals_result = {}
    child_model = xgb.train(
        params=FINETUNE_PARAMS,
        dtrain=dtrain,
        num_boost_round=FINETUNE_NUM_BOOST_ROUND,
        xgb_model=base_model,  # warm-start from parent weights
        evals=evals,
        early_stopping_rounds=10,
        evals_result=evals_result,
        verbose_eval=5
    )

    logger.info(f"Fine-tuning complete. Best iteration: {child_model.best_iteration}")
    return child_model


def evaluate_on_holdout(
    model: xgb.Booster, holdout_df: pd.DataFrame, model_name: str = "Model"
) -> Dict[str, float]:
    """Evaluate a model on the held-out test set."""
    target_col = 'demand'
    X_holdout = holdout_df.drop(columns=[target_col])
    y_holdout = holdout_df[target_col]

    dmatrix = xgb.DMatrix(X_holdout, feature_names=list(X_holdout.columns))
    y_pred = model.predict(dmatrix)

    metrics = {
        'mae': mean_absolute_error(y_holdout, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_holdout, y_pred)),
        'r2': r2_score(y_holdout, y_pred)
    }

    logger.info(f"{model_name} hold-out -> MAE: {metrics['mae']:,.2f} | RMSE: {metrics['rmse']:,.2f} | R²: {metrics['r2']:.4f}")
    return metrics


def compare_and_select(
    parent_metrics: Dict, child_metrics: Dict
) -> Tuple[str, float, bool]:
    """
    Select the deployment model based on hold-out MAE improvement.

    Child must achieve at least IMPROVEMENT_THRESHOLD% better MAE than parent
    to be deployed. This guards against deploying a marginally better child that
    could be explained by sampling variance alone.
    """
    parent_mae = parent_metrics['mae']
    child_mae = child_metrics['mae']
    improvement_pct = ((parent_mae - child_mae) / parent_mae) * 100

    logger.info(f"Parent MAE: {parent_mae:,.2f} | Child MAE: {child_mae:,.2f} | Improvement: {improvement_pct:.2f}%")

    if improvement_pct >= IMPROVEMENT_THRESHOLD:
        logger.info(f"[DEPLOY] Child model deployed (improvement: {improvement_pct:.2f}%)")
        return "CHILD", improvement_pct, True
    elif improvement_pct > 0:
        logger.info(f"[RETAIN] Parent retained (improvement {improvement_pct:.2f}% below {IMPROVEMENT_THRESHOLD}% threshold)")
        return "PARENT", improvement_pct, False
    else:
        logger.info(f"[REJECT] Parent retained (child is worse by {abs(improvement_pct):.2f}%)")
        return "PARENT", improvement_pct, False


def deploy_model(base_model: xgb.Booster, child_model: xgb.Booster, deploy_child: bool) -> None:
    """Write the selected model to the production path and update metadata."""
    if deploy_child:
        child_model.save_model(str(PRODUCTION_MODEL_PATH))
        child_model.save_model(str(CHILD_MODEL_PATH))
        logger.info(f"Child model deployed to {PRODUCTION_MODEL_PATH}")
    else:
        shutil.copy(BASE_MODEL_PATH, PRODUCTION_MODEL_PATH)
        logger.info(f"Parent model deployed to {PRODUCTION_MODEL_PATH}")

    metadata = {
        'model_version': 'v2.0_covid_adapted' if deploy_child else 'v1.0_baseline',
        'deployed_at': datetime.now().isoformat(),
        'deployed_model': 'child' if deploy_child else 'parent',
        'parent_model_path': str(BASE_MODEL_PATH),
        'child_model_path': str(CHILD_MODEL_PATH) if deploy_child else None
    }
    metadata_path = MODELS_DIR / 'production_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Production metadata saved to {metadata_path}")


def plot_comparison(parent_metrics: Dict, child_metrics: Dict, output_path: Path) -> None:
    metrics = ['mae', 'rmse']
    parent_vals = [parent_metrics[m] for m in metrics]
    child_vals = [child_metrics[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, parent_vals, width, label='Parent (Base)', color='steelblue')
    ax.bar(x + width/2, child_vals, width, label='Child (Fine-tuned)', color='coral')
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Error', fontsize=12)
    ax.set_title('Parent vs. Child Model (Hold-Out Set)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Comparison plot saved to {output_path}")


def log_to_mlflow(
    child_model: xgb.Booster, parent_metrics: Dict,
    child_metrics: Dict, improvement_pct: float, deploy_child: bool
) -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="child_model_covid_adaptation"):
        mlflow.log_params(FINETUNE_PARAMS)
        mlflow.log_param("num_boost_round", FINETUNE_NUM_BOOST_ROUND)
        mlflow.log_param("finetune_end_date", FINETUNE_END_DATE)

        mlflow.log_metric("parent_mae_holdout", parent_metrics['mae'])
        mlflow.log_metric("parent_rmse_holdout", parent_metrics['rmse'])
        mlflow.log_metric("child_mae_holdout", child_metrics['mae'])
        mlflow.log_metric("child_rmse_holdout", child_metrics['rmse'])
        mlflow.log_metric("improvement_pct", improvement_pct)

        mlflow.xgboost.log_model(child_model, "model")

        comparison_plot = REPORTS_DIR / 'parent_vs_child_comparison.png'
        if comparison_plot.exists():
            mlflow.log_artifact(str(comparison_plot))

        mlflow.set_tag("model_type", "transfer_learning")
        mlflow.set_tag("parent_model", "base_model_2015_2019")
        mlflow.set_tag("deployed", str(deploy_child))

        logger.info(f"MLflow run ID: {mlflow.active_run().info.run_id}")


def main():
    logger.info("=" * 60)
    logger.info("STARTING SELF-HEALING RETRAINING PIPELINE")
    logger.info("=" * 60)

    try:
        logger.info("[1/8] Checking drift status...")
        if not check_drift_status():
            logger.info("Retraining not required. Exiting.")
            return

        logger.info("[2/8] Loading base model...")
        base_model = load_base_model()

        logger.info("[3/8] Loading and splitting 2020 data...")
        finetune_df, validation_df, holdout_df = load_2020_data()

        logger.info("[4/8] Fine-tuning model (transfer learning)...")
        child_model = finetune_model(base_model, finetune_df, validation_df)

        logger.info("[5/8] Evaluating parent on hold-out...")
        parent_metrics = evaluate_on_holdout(base_model, holdout_df, "Parent")

        logger.info("[6/8] Evaluating child on hold-out...")
        child_metrics = evaluate_on_holdout(child_model, holdout_df, "Child")

        logger.info("[7/8] Comparing models and selecting for deployment...")
        selected, improvement_pct, deploy_child = compare_and_select(parent_metrics, child_metrics)
        plot_comparison(parent_metrics, child_metrics, REPORTS_DIR / 'parent_vs_child_comparison.png')

        logger.info("[8/8] Deploying model and logging to MLflow...")
        deploy_model(base_model, child_model, deploy_child)
        log_to_mlflow(child_model, parent_metrics, child_metrics, improvement_pct, deploy_child)

        logger.info("RETRAINING PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"  Selected: {selected} | Improvement: {improvement_pct:.2f}%")
        logger.info(f"  Production model: {PRODUCTION_MODEL_PATH}")

    except Exception as e:
        logger.error(f"RETRAINING FAILED: {str(e)}")
        raise


if __name__ == "__main__":
    main()
