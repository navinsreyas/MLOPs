"""
Automated Pipeline Runner

Executes all pipeline stages in sequence:
  1. Data Processing
  2. Base Model Training
  3. Drift Detection
  4. Self-Healing Retraining

Usage:
    python run_pipeline.py [--skip-validation]
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime
import argparse


class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(message):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{message.center(70)}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}\n")


def print_success(message):
    print(f"{Colors.OKGREEN}[OK] {message}{Colors.ENDC}")


def print_error(message):
    print(f"{Colors.FAIL}[FAIL] {message}{Colors.ENDC}")


def print_warning(message):
    print(f"{Colors.WARNING}[WARN] {message}{Colors.ENDC}")


def run_script(script_path: Path, description: str) -> bool:
    """Run a pipeline stage script and return True on success."""
    try:
        print(f"Running: {script_path}")
        subprocess.run([sys.executable, str(script_path)], check=True, text=True)
        print_success(f"{description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"{description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print_error(f"Unexpected error in {description}: {str(e)}")
        return False


def validate_environment(base_dir: Path) -> bool:
    validation_script = base_dir / 'validate_setup.py'
    if not validation_script.exists():
        print_warning("validate_setup.py not found — skipping validation")
        return True

    try:
        result = subprocess.run([sys.executable, str(validation_script)], text=True)
        if result.returncode != 0:
            print_error("Environment validation failed — fix issues above before continuing")
            return False
        return True
    except Exception as e:
        print_error(f"Validation error: {str(e)}")
        return False


def run_pipeline(skip_validation: bool = False) -> bool:
    start_time = datetime.now()
    base_dir = Path(__file__).parent

    print_header("SMART GRID MLOPS PIPELINE")
    print(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    if not skip_validation:
        print_header("ENVIRONMENT VALIDATION")
        if not validate_environment(base_dir):
            return False
    else:
        print_warning("Skipping environment validation (--skip-validation)")

    stages = [
        {'script': base_dir / 'src' / 'pipeline' / '1_process_data.py', 'description': 'Data Processing',         'step': 1},
        {'script': base_dir / 'src' / 'pipeline' / '2_train_base.py',   'description': 'Base Model Training',     'step': 2},
        {'script': base_dir / 'src' / 'pipeline' / '3_detect_drift.py', 'description': 'Drift Detection',         'step': 3},
        {'script': base_dir / 'src' / 'pipeline' / '4_retrain.py',      'description': 'Self-Healing Retraining', 'step': 4},
    ]

    for stage in stages:
        print_header(f"STAGE {stage['step']}: {stage['description'].upper()}")

        if not stage['script'].exists():
            print_error(f"Script not found: {stage['script']}")
            return False

        if not run_script(stage['script'], stage['description']):
            print_error(f"Pipeline aborted at stage {stage['step']}")
            return False

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print_header("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Duration: {duration:.2f}s ({duration/60:.1f} min)\n")
    print(f"{Colors.OKGREEN}Next steps:{Colors.ENDC}")
    print(f"  mlflow ui                                    # view experiment tracking")
    print(f"  open reports/drift_report_*.html             # view drift report")
    print(f"  uvicorn src.api.app:app --reload             # start API server")

    return True


def main():
    parser = argparse.ArgumentParser(description='Run the complete MLOps pipeline')
    parser.add_argument('--skip-validation', action='store_true',
                        help='Skip environment validation')
    args = parser.parse_args()
    sys.exit(0 if run_pipeline(skip_validation=args.skip_validation) else 1)


if __name__ == "__main__":
    main()
