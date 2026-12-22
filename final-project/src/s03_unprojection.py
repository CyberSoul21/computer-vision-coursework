"""Unproject keypoints with Lab 5 and check the inverse camera model."""
import numpy as np

import config as cfg
import cvLibrary as cvl
import plotUtils as pu
import s01_dataset
import s02_matching
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s03_unprojection')
RAY_DIR = OUT_DIR / 'rays'


def unprojectAll(xData, K, D):
    """Lab 5 unprojection of the keypoints of every image -> list of (3xN) unit rays."""
    return [cvl.kannalaBrandtUnprojection(x, K, D) for x in xData]


def rayAngles(v):
    """Angle theta (deg) between each ray and the optical axis: theta = arccos(v_z)."""
    return np.degrees(np.arccos(np.clip(v[2], -1.0, 1.0)))


def roundTripError(v, x, K, D):
    """
    Project the rays back (Lab 5 kannalaBrandtProjection) and compare with the
    original pixels. The projection only depends on the direction, so the unit
    ray can be used as the 3D point.
     -output:
         err: (N,) error in pixels (should be ~1e-10).
    """
    xProj = cvl.kannalaBrandtProjection(v, K, D)
    return np.linalg.norm(xProj[:2] - x[:2], axis=0)


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, D, names = ds['K'], ds['D'], ds['names']
    xData = s02_matching.loadKeypoints()
    v = unprojectAll(xData, K, D)

    # ---- checks
    theta = [rayAngles(vi) for vi in v]
    rtErr = [roundTripError(vi, xi, K, D) for vi, xi in zip(v, xData)]
    normErr = [np.abs(np.linalg.norm(vi, axis=0) - 1).max() for vi in v]

    # Save the arrays in the lab text format.
    RAY_DIR.mkdir(exist_ok=True)
    for i, vi in enumerate(v):
        np.savetxt(RAY_DIR / f'v{i}.txt', vi)

    rows = [{'image': names[i], 'keypoints': v[i].shape[1],
             'theta_max_deg': round(float(theta[i].max()), 2),
             f'pct_over_{cfg.PINHOLE_REF_DEG}deg': round(100 * float((theta[i] > cfg.PINHOLE_REF_DEG).mean()), 1),
             'pct_over_60deg': round(100 * float((theta[i] > 60).mean()), 1),
             'pct_over_70deg': round(100 * float((theta[i] > 70).mean()), 1),
             'roundtrip_max_px': float(rtErr[i].max())}
            for i in range(len(v))]
    saveTable(rows, cfg.TABLES_DIR / 's03_unprojection.csv')
    print(f'Maximum round-trip error: {max(e.max() for e in rtErr):.2e} px')
    print(f'Maximum unit norm error: {max(normErr):.2e}')

    i = cfg.RAYS_PLOT_IMAGE
    image = s01_dataset.loadImage(ds['paths'][i])
    pu.plotRayAngles(theta, image, xData[i], theta[i], names[i], OUT_DIR / 'rayAngles.png')
    pu.plotRays3D(image, xData[i], v[i], theta[i], names[i], OUT_DIR / 'rays3D.png',
                  cfg.RAYS_PLOT_N, cfg.SEED)
    pu.finish(show)


def load():
    n = len(s01_dataset.imageList())
    return {'v': [np.loadtxt(RAY_DIR / f'v{i}.txt', ndmin=2) for i in range(n)]}


if __name__ == '__main__':
    run(show=True)
