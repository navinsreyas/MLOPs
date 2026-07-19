"""
Environment Validation Script

Quick check to ensure all dependencies are installed and the environment is ready
for running the Smart Grid MLOps pipeline.

Usage:
    python validate_setup.py
"""

import sys

from src.paths import RAW_DATA_PATH, REPO_ROOT

def check_python_version():
    """Check Python version."""
    version = sys.version_info
    print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("  ⚠️  WARNING: Python 3.8+ recommended")
        return False
    return True

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = {
        'pandas': 'Data manipulation',
        'numpy': 'Numerical computing',
        'xgboost': 'Gradient boosting',
        'mlflow': 'Experiment tracking',
        'sklearn': 'Machine learning utilities',
        'evidently': 'Drift detection',
        'fastapi': 'API framework',
        'uvicorn': 'ASGI server',
        'matplotlib': 'Visualization',
        'seaborn': 'Statistical visualization',
        'pydantic': 'Data validation'
    }

    print("\nChecking dependencies...")
    all_installed = True

    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"  ✓ {package:15s} - {description}")
        except ImportError:
            print(f"  ✗ {package:15s} - MISSING! ({description})")
            all_installed = False

    return all_installed

def check_data_file():
    """Check if raw data file exists."""
    data_path = RAW_DATA_PATH

    print(f"\nChecking data file...")
    if data_path.exists():
        import pandas as pd
        df = pd.read_csv(data_path)
        print(f"  ✓ complete_dataset.csv found")
        print(f"    - Rows: {len(df):,}")
        print(f"    - Columns: {len(df.columns)}")
        return True
    else:
        print(f"  ✗ complete_dataset.csv NOT FOUND at {data_path}")
        return False

def check_folder_structure():
    """Check if required folders exist."""
    base_dir = REPO_ROOT
    required_folders = ['data/raw', 'data/reference', 'data/current',
                       'models', 'reports', 'logs', 'src']

    print("\nChecking folder structure...")
    all_exist = True

    for folder in required_folders:
        folder_path = base_dir / folder
        if folder_path.exists():
            print(f"  ✓ {folder}")
        else:
            print(f"  ✗ {folder} - MISSING!")
            all_exist = False

    return all_exist

def check_scripts():
    """Check if all required scripts exist."""
    base_dir = REPO_ROOT
    required_scripts = [
        'src/pipeline/1_process_data.py',
        'src/pipeline/2_train_base.py',
        'src/pipeline/3_detect_drift.py',
        'src/pipeline/4_retrain.py',
        'src/api/app.py'
    ]

    print("\nChecking pipeline scripts...")
    all_exist = True

    for script in required_scripts:
        script_path = base_dir / script
        if script_path.exists():
            size = script_path.stat().st_size
            print(f"  ✓ {script:30s} ({size:,} bytes)")
        else:
            print(f"  ✗ {script:30s} - MISSING!")
            all_exist = False

    return all_exist

def main():
    """Run all validation checks."""
    print("="*80)
    print("SMART GRID MLOPS PIPELINE - ENVIRONMENT VALIDATION")
    print("="*80)

    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Data File", check_data_file),
        ("Folder Structure", check_folder_structure),
        ("Pipeline Scripts", check_scripts)
    ]

    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} check failed: {str(e)}")
            results.append((name, False))

    # Summary
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)

    all_passed = all(result for _, result in results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status:10s} - {name}")

    print("\n" + "="*80)

    if all_passed:
        print("✓ ALL CHECKS PASSED - Environment is ready!")
        print("\nYou can now run the pipeline:")
        print("  1. python -m src.pipeline.1_process_data")
        print("  2. python -m src.pipeline.2_train_base")
        print("  3. python -m src.pipeline.3_detect_drift")
        print("  4. python -m src.pipeline.4_retrain")
        print("  5. uvicorn src.api.app:app --reload")
        return 0
    else:
        print("✗ SOME CHECKS FAILED - Please fix the issues above")
        print("\nTo install missing dependencies:")
        print("  conda activate mlops_env")
        print("  pip install pandas numpy xgboost mlflow scikit-learn evidently fastapi uvicorn matplotlib seaborn")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
