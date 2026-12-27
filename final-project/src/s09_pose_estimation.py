"""Register one additional new image against the fixed step 08 map."""
import numpy as np

import config as cfg
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
import s05_feature_tracks
import s08_bundle_adjustment
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s09_pose_estimation', cfg.MAP_DIR)


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, D, names = ds['K'], ds['D'], ds['names']
    xData = s02_matching.loadKeypoints()
    rays = s03_unprojection.load()['v']
    scene = s08_bundle_adjustment.load()
    X_w = scene['X_w']
    tracks = s05_feature_tracks.load()[scene['trackIds']]

    # Try the most connected new cameras first. Never use the old image here.
    counts = (tracks >= 0).sum(axis=0)
    candidates = [k for k in np.flatnonzero(~ds['isOld'])
                  if k not in scene['initPair'] and counts[k] >= cfg.PNP_MIN_INLIERS]

    for k in sorted(candidates, key=lambda k: -counts[k]):
        visible = tracks[:, k] >= 0
        idx = tracks[visible, k]
        X = X_w[:, visible]
        x = xData[k][:, idx]
        v = rays[k][:, idx]

        print(f'{names[k]}: {len(idx)} map observations')
        result = fs.estimatePose(X, x, v, K, D, cfg.PNP_THRESHOLD_PX,
                                 cfg.PNP_MAX_ATTEMPTS, cfg.SEED)
        if result is None:
            continue
        pose, inliers, before, after = result
        print(f'  Refined pose: {inliers.sum()} inliers')
        if inliers.sum() >= cfg.PNP_MIN_INLIERS:
            break
    else:
        raise RuntimeError('No new camera met the minimum pose inlier count.')

    # Compare both poses on exactly the same observations.
    rmseBefore = np.sqrt(np.mean(before[inliers]**2))
    rmseAfter = np.sqrt(np.mean(after[inliers]**2))
    print(f'Pixel RMSE on final inliers: {rmseBefore:.3f} -> {rmseAfter:.3f}')

    np.savetxt(OUT_DIR / 'cameraIdx.txt', [k], fmt='%d')
    np.savetxt(OUT_DIR / f'T_w_c{k}.txt', pose)
    np.savetxt(OUT_DIR / 'trackIds.txt', scene['trackIds'][visible], fmt='%d')
    np.savetxt(OUT_DIR / 'inliers.txt', inliers, fmt='%d')
    saveTable([{
        'image': names[k], 'correspondences': len(idx), 'inliers': inliers.sum(),
        'threshold_px': cfg.PNP_THRESHOLD_PX, 'within_3px': (after[inliers] <= 3).sum(),
        'rmse_before_px': round(rmseBefore, 4), 'rmse_after_px': round(rmseAfter, 4)
    }], cfg.MAP_TABLES_DIR / 's09_pose_estimation.csv')

    poses = scene['T_w_c']
    i, j = scene['initPair']
    angles = fs.triangulationAngles(X_w, poses[i], poses[j])
    pu.plotMap(X_w, np.empty((4, 0)), angles, {**poses, k: pose}, names,
               OUT_DIR / 'cameraPose.png', title=f'Map with {names[k]}')
    image = s01_dataset.loadImage(ds['paths'][k])
    pu.plotReprojection(X[:, inliers], {k: pose}, {k: idx[inliers]}, xData,
                        {k: image}, K, D, names, OUT_DIR / 'reprojection.png',
                        title=f'{names[k]}: {inliers.sum()} pose inliers')
    pu.plotPoseErrors(before, after, inliers, cfg.PNP_THRESHOLD_PX,
                      OUT_DIR / 'reprojectionErrors.png')
    pu.finish(show)


def load():
    """Track IDs and inlier mask use the same order as the candidate observations."""
    k = int(np.loadtxt(OUT_DIR / 'cameraIdx.txt'))
    return {'cameraIdx': k, 'T_w_c': np.loadtxt(OUT_DIR / f'T_w_c{k}.txt'),
            'trackIds': np.loadtxt(OUT_DIR / 'trackIds.txt', dtype=int, ndmin=1),
            'inliers': np.loadtxt(OUT_DIR / 'inliers.txt', dtype=int, ndmin=1).astype(bool)}


if __name__ == '__main__':
    run(show=True)
