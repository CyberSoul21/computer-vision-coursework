"""Refine the two-view map from step 07 with camera 1 fixed at the origin."""
import time

import numpy as np

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s05_feature_tracks
import s06_relative_pose
import s07_triangulation
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s08_bundle_adjustment', cfg.MAP_DIR)


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, D, names = ds['K'], ds['D'], ds['names']
    xData = s02_matching.loadKeypoints()
    tracks = s05_feature_tracks.load()
    pose = s06_relative_pose.load()
    scene = s07_triangulation.load()

    i, j = pose['initPair']
    T1, T2 = pose['T_w_c'][i], pose['T_w_c'][j]
    X_w, trackIds = scene['X_w'], scene['trackIds']
    if not np.allclose(T1, np.eye(4)):
        raise ValueError('The first camera must define the world frame.')

    # Match the order of the observations to the columns of X_w.
    indices = {k: tracks[trackIds, k] for k in (i, j)}
    if np.any(indices[i] < 0) or np.any(indices[j] < 0):
        raise ValueError('Every map point must be observed in both initial views.')
    x1 = xData[i][:, indices[i]]
    x2 = xData[j][:, indices[j]]

    # T_21 maps camera 1 to camera 2. Saved poses map cameras to the world.
    T_21 = cvl.invert_transform(T2) @ T1
    start = time.perf_counter()
    T_opt, X_opt, resBefore, resAfter = fs.bundleAdjustmentFisheye(
        x1, x2, K, D, T_21, X_w
    )
    elapsed = time.perf_counter() - start
    poses = {i: T1, j: T1 @ cvl.invert_transform(T_opt)}

    # Each consecutive (du, dv) pair represents one observation.
    before = np.linalg.norm(resBefore.reshape(-1, 2), axis=1)
    after = np.linalg.norm(resAfter.reshape(-1, 2), axis=1)
    rmseBefore = np.sqrt(np.mean(before**2))
    rmseAfter = np.sqrt(np.mean(after**2))
    if not np.isfinite(rmseAfter) or rmseAfter > rmseBefore + 1e-10:
        raise RuntimeError('Invalid or increased reprojection error after BA.')

    for k in (i, j):
        rays = cvl.kannalaBrandtUnprojection(xData[k][:, indices[k]], K, D)
        X_c = cvl.invert_transform(poses[k]) @ X_opt
        if not fs.positiveDepth(X_c, rays).all():
            raise RuntimeError(f'Invalid point depth in {names[k]} after BA.')

    np.savetxt(OUT_DIR / 'initPair.txt', [[i, j]], fmt='%d')
    for k in (i, j):
        np.savetxt(OUT_DIR / f'T_w_c{k}.txt', poses[k])
    np.savetxt(OUT_DIR / 'X_w.txt', X_opt)
    np.savetxt(OUT_DIR / 'trackIds.txt', trackIds, fmt='%d')
    saveTable([{
        'image_world': names[i], 'image_2': names[j], 'points': len(trackIds),
        'rmse_before_px': round(rmseBefore, 4), 'rmse_after_px': round(rmseAfter, 4),
        'median_before_px': round(np.median(before), 4),
        'median_after_px': round(np.median(after), 4), 'time_s': round(elapsed, 3)
    }], cfg.MAP_TABLES_DIR / 's08_bundle_adjustment.csv')

    print(f'{names[i]} and {names[j]}: {len(trackIds)} points, BA took {elapsed:.2f} s')
    print(f'Reprojection RMSE: {rmseBefore:.4f} -> {rmseAfter:.4f} px')

    images = {k: s01_dataset.loadImage(ds['paths'][k]) for k in (i, j)}
    angles = fs.triangulationAngles(X_opt, T1, poses[j])
    pu.plotBAErrors(before, after, OUT_DIR / 'reprojectionErrors.png')
    pu.plotReprojection(X_opt, poses, indices, xData, images, K, D, names,
                        OUT_DIR / 'reprojection.png', title='Fisheye reprojection after BA')
    pu.plotMap(X_opt, np.empty((4, 0)), angles, poses, names,
               OUT_DIR / 'map3D.png', title='Map after BA')
    pu.finish(show)


def load():
    """Load optimised camera-to-world poses and homogeneous points in track order."""
    pair = tuple(np.loadtxt(OUT_DIR / 'initPair.txt', dtype=int).tolist())
    return {
        'initPair': pair,
        'T_w_c': {k: np.loadtxt(OUT_DIR / f'T_w_c{k}.txt') for k in pair},
        'X_w': np.loadtxt(OUT_DIR / 'X_w.txt', ndmin=2),
        'trackIds': np.loadtxt(OUT_DIR / 'trackIds.txt', dtype=int, ndmin=1)
    }


if __name__ == '__main__':
    run(show=True)
