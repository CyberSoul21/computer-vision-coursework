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
TABLES_DIR.mkdir(parents=True, exist_ok=True)          # tables of every step (slides)
FIGURES_DIR = ROOT / 'presentation' / 'figures'


def stepDir(name, root=None):
    """Output folder of a step (created if missing), e.g. stepDir('s01_dataset')."""
    d = (root or RESULTS_DIR) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# Steps 06–11 share the baseline folders unless a separate experiment is requested.
INITIAL_PAIR_OVERRIDE = None
MAP_DIR = RESULTS_DIR
MAP_TABLES_DIR = TABLES_DIR


def useInitialPair(i, j, triAngle=None):
    """Select the experiment before importing steps 06–11."""
    global INITIAL_PAIR_OVERRIDE, MAP_DIR, MAP_TABLES_DIR, MIN_TRI_ANGLE_DEG
    INITIAL_PAIR_OVERRIDE = (i, j)
    if triAngle is None:
        MAP_DIR = stepDir(f's11b_pair_{i}_{j}')
    else:
        MIN_TRI_ANGLE_DEG = triAngle
        MAP_DIR = stepDir(f's11c_pair_{i}_{j}_angle_{triAngle}')
    MAP_TABLES_DIR = stepDir('tables', MAP_DIR)


SEED = 0

# s02: SuperPoint and LightGlue
SP_MAX_KEYPOINTS = 2048
SP_DETECTION_THRESHOLD = 0.0001
SP_RESIZE = 1350             # long edge, in pixels
LG_FILTER_THRESHOLD = 0.05

# s04: RANSAC and initial pair selection
ESS_THRESHOLD_PX = 2.0       # angular tolerance = centre pixels / fx
ESS_RANSAC_P = 0.999
ESS_MAX_ATTEMPTS = 20000
ESS_WORKERS = 30             # parallel step 04 only, use 1 for sequential execution
MIN_PAIR_INLIERS = 30        # minimum for a graph edge
INIT_MIN_INLIERS = 100
INIT_MIN_PARALLAX_DEG = 4.0  # approximate, after fitting a pure rotation

# s04b: view-graph loop consistency
LOOP_MAX_DEG = 2.25                 # rotation loop error R_bc R_ab vs R_ac
LOOP_MIN_TRIPLETS = 1              # consistent triplets needed to keep an edge
LOOP_INIT_MIN_PARALLAX_DEG = 1.5   # replaces INIT_MIN_PARALLAX_DEG (13-17 has <= 1.57 deg)

# s05 and s07: tracks and two-view triangulation
MIN_TRACK_LENGTH = 2
TRI_MAX_RESIDUAL_PX = 2.0    # same centre-pixel convention, in both views
MIN_TRI_ANGLE_DEG = 1.5

# s09: EPnP hypotheses and fisheye pose refinement
PNP_THRESHOLD_PX = 5.0     # centre-equivalent for RANSAC, actual pixels after refinement
PNP_MIN_INLIERS = 10
PNP_MAX_ATTEMPTS = 5000

# Figures and diagnostics only
RAYS_PLOT_IMAGE = 0
RAYS_PLOT_N = 300
PINHOLE_REF_DEG = 45
N_EPIPOLAR_CURVES = 10
TRACK_PATCH_HALF = 40
LOW_TRI_ANGLE_DEG = 1.0
PLOT_PERCENTILE = 95
