"""
config.py - Paths and parameters shared by all the steps.
All paths are absolute (built from this file), so the scripts work
whatever the current working directory is.
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT        = Path(__file__).resolve().parents[1]      # final-project/
DATA_DIR    = ROOT / 'data'
OLD_DIR     = DATA_DIR / 'old'
NEW_DIR     = DATA_DIR / 'new'
CALIB_FILE  = DATA_DIR / 'calib.yaml'
RESULTS_DIR = ROOT / 'results'
TABLES_DIR  = RESULTS_DIR / 'tables'
FIGURES_DIR = ROOT / 'presentation' / 'figures'


def stepDir(name):
    """Output folder of a step (created if missing), e.g. stepDir('s01_dataset')."""
    d = RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ general
SEED = 0                    # every random process (RANSAC) uses it -> reproducible
