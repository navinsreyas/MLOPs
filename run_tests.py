"""
Test Runner for Smart Grid MLOps Pipeline

Runs pytest tests and generates coverage report.

Usage:
    python run_tests.py [options]

Options:
    --unit          Run only unit tests
    --coverage      Generate coverage report
    --verbose       Verbose output
    --markers       Show available test markers

Examples:
    python run_tests.py
    python run_tests.py --coverage
    python run_tests.py --unit --verbose
"""

import subprocess
import sys
from pathlib import Path
import argparse

def run_tests(args):
    """
    Run pytest with specified options.

    Args:
        args: Parsed command-line arguments
    """
    # Base pytest command
    cmd = [sys.executable, "-m", "pytest"]

    # Add test path
    cmd.append("tests/")

    # Add options based on arguments
    if args.verbose:
        cmd.append("-vv")
    else:
        cmd.append("-v")

    if args.unit:
        cmd.extend(["-m", "unit"])

    if args.coverage:
        cmd.extend([
            "--cov=src",
            "--cov-report=html",
            "--cov-report=term"
        ])

    if args.markers:
        cmd.append("--markers")

    # Add color
    cmd.append("--color=yes")

    # Print command
    print(f"Running: {' '.join(cmd)}\n")

    # Run tests
    result = subprocess.run(cmd)

    # Return exit code
    return result.returncode


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run tests for Smart Grid MLOps Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--unit",
        action="store_true",
        help="Run only unit tests (marked with @pytest.mark.unit)"
    )

    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Generate code coverage report"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output (-vv)"
    )

    parser.add_argument(
        "--markers",
        action="store_true",
        help="Show available pytest markers"
    )

    args = parser.parse_args()

    # Check if pytest is installed
    try:
        import pytest
    except ImportError:
        print("Error: pytest not installed")
        print("Install with: pip install pytest pytest-cov")
        return 1

    # Run tests
    exit_code = run_tests(args)

    # Print summary
    if exit_code == 0:
        print("\n" + "="*80)
        print("[SUCCESS] All tests passed!")
        print("="*80)
        if args.coverage:
            print("\nCoverage report generated: htmlcov/index.html")
    else:
        print("\n" + "="*80)
        print("[FAILED] Some tests failed")
        print("="*80)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
