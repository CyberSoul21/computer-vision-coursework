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


def stepDir(name):
    """Output folder of a step (created if missing), e.g. stepDir('s01_dataset')."""
    d = RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ general
SEED = 0                    # every random process (RANSAC) uses it -> reproducible

# ------------------------------------------------------------------ s02 matching
SP_MAX_KEYPOINTS       = 2048    # SuperPoint: max keypoints per image
SP_DETECTION_THRESHOLD = 0.0001#0.0005  # SuperPoint default
SP_RESIZE              = 1350#1024    # long edge used by SuperPoint; keypoints are mapped
                                 # back to full resolution (1350x1012) by LightGlue
LG_FILTER_THRESHOLD    = 0.05#0.1     # LightGlue: minimum match confidence (default)

# ------------------------------------------------------------------ s03 unprojection
RAYS_PLOT_IMAGE = 0      # image shown in rays3D.png (0 = old image)
RAYS_PLOT_N     = 300    # rays drawn in 3D (random subset with SEED, so the plot is readable)
PINHOLE_REF_DEG = 45     # half-angle of the reference cone (roughly a normal pinhole camera)

# ------------------------------------------------------------------ s04 essential matrix
ESS_THRESHOLD_PX      = 2.0    # RANSAC inlier threshold, in pixels at the image centre
                               # (converted to radians: thr = ESS_THRESHOLD_PX / fx)
ESS_RANSAC_P          = 0.999  # probability of drawing one outlier-free sample
ESS_MAX_ATTEMPTS      = 20000
MIN_PAIR_INLIERS      = 30     # below this, a pair is not an edge of the match graph
INIT_MIN_INLIERS      = 100    # initial pair: minimum inliers ...
INIT_MIN_PARALLAX_DEG = 2.0    # ... and minimum median parallax (deg)
N_EPIPOLAR_CURVES     = 10     # curves drawn in initPair_epipolar.png

# ------------------------------------------------------------------ s05 feature tracks
MIN_TRACK_LENGTH  = 2      # tracks seen in fewer images are discarded
TRACK_PATCH_HALF  = 40     # trackExample.png: half size (px) of the patch around each keypoint

# ------------------------------------------------------------------ s06 relative pose
LOW_TRI_ANGLE_DEG = 1.0    # statistics: % of points with a triangulation angle below this
PLOT_PERCENTILE   = 95     # 3D plots: axis limits from this percentile of the points (far points off-plot)

# ------------------------------------------------------------------ s07 triangulation
TRI_MAX_RESIDUAL_PX = 2.0  # max angular residual in every observing camera (px at the centre, /fx -> rad)
MIN_TRI_ANGLE_DEG   = 1.5  # min (largest) triangulation angle between observing cameras (COLMAP default)
