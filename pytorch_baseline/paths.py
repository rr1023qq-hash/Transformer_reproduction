"""Default paths shared by the baseline command-line entry points."""

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = REPOSITORY_ROOT / "pytorch_baseline" / "data" / "raw"
PROCESSED_DATA_DIR = REPOSITORY_ROOT / "pytorch_baseline" / "data" / "processed"
CHECKPOINTS_DIR = REPOSITORY_ROOT / "pytorch_baseline" / "models" / "checkpoints"
LOGS_DIR = REPOSITORY_ROOT / "experiments" / "logs"
RESULTS_DIR = REPOSITORY_ROOT / "experiments" / "results"


def repository_path(path):
    """Resolve CLI and configuration paths from the repository root."""
    return (REPOSITORY_ROOT / path).resolve()
