"""
Clean temporary and generated files from the project.

Usage:
    python scripts/clean.py
"""

from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def remove_directory(path):
    """Remove a directory if it exists."""

    if path.exists() and path.is_dir():
        shutil.rmtree(path)
        print(f"Removed directory: {path.relative_to(PROJECT_ROOT)}")


def remove_file(path):
    """Remove a file if it exists."""

    if path.exists() and path.is_file():
        path.unlink()
        print(f"Removed file: {path.relative_to(PROJECT_ROOT)}")


def clean_project():
    """Remove temporary Python and Jupyter files."""

    # Remove Python cache directories
    for path in PROJECT_ROOT.rglob("__pycache__"):
        remove_directory(path)

    # Remove Jupyter checkpoint directories
    for path in PROJECT_ROOT.rglob(".ipynb_checkpoints"):
        remove_directory(path)

    # Remove compiled Python files
    for path in PROJECT_ROOT.rglob("*.pyc"):
        remove_file(path)

    print("\nProject cleanup completed successfully.")


if __name__ == "__main__":
    clean_project()