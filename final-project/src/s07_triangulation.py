"""Triangulate the initial pair with Lab 5. Each column of X_w keeps its track ID."""
import numpy as np

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
import s05_feature_tracks
import s06_relative_pose
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s07_triangulation', cfg.MAP_DIR)


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, D, names = ds['K'], ds['D'], ds['names']
    tracks = s05_feature_tracks.load()
    pose = s06_relative_pose.load()
    i, j = pose['initPair']
    poses = pose['T_w_c']
    T1, T2 = poses[i], poses[j]

    # A track contributes one ray per camera. Missing observations use index -1.
    shared = np.flatnonzero((tracks[:, i] >= 0) & (tracks[:, j] >= 0))
    if shared.size == 0:
        raise ValueError('The initial cameras have no shared tracks.')
    v = s03_unprojection.load()['v']
    v1 = v[i][:, tracks[shared, i]]
    v2 = v[j][:, tracks[shared, j]]

    # Parallel rays may give points at infinity. Reject them before measuring angles.
    with np.errstate(divide='ignore', invalid='ignore'):
        X = cvl.triangulateRaysPlanes(v1, v2, T1, T2)
        front = (fs.positiveDepth(cvl.invert_transform(T1) @ X, v1) &
                 fs.positiveDepth(cvl.invert_transform(T2) @ X, v2))
    candidates = X[:, front]
    error1 = fs.angularResiduals(candidates, T1, v1[:, front])
    error2 = fs.angularResiduals(candidates, T2, v2[:, front])
    error = np.maximum(error1, error2)
    angle = fs.triangulationAngles(candidates, T1, T2)

    # Convert the tolerance at the image centre to radians.
    accurate = error < cfg.TRI_MAX_RESIDUAL_PX / K[0, 0]
    keep = accurate & (angle >= cfg.MIN_TRI_ANGLE_DEG)
    if not keep.any():
        raise ValueError('No point passed the depth, angular error and parallax checks.')
    X_w = candidates[:, keep]
    trackIds = shared[front][keep]
    np.savetxt(OUT_DIR / 'X_w.txt', X_w)
    np.savetxt(OUT_DIR / 'trackIds.txt', trackIds, fmt='%d')

    # Measure true pixel errors using the original fisheye observations.
    xData = s02_matching.loadKeypoints()
    indices = {k: tracks[trackIds, k] for k in (i, j)}
    errors = []
    for k in (i, j):
        X_c = cvl.invert_transform(poses[k]) @ X_w
        projected = cvl.kannalaBrandtProjection(X_c, K, D)
        observed = xData[k][:, indices[k]]
        errors.append(np.linalg.norm(projected[:2] - observed[:2], axis=0))

    rmse = np.sqrt(np.mean(np.square(errors)))
    third = ((tracks[trackIds] >= 0).sum(axis=1) >= 3).sum()
    print(f'{len(trackIds)}/{len(shared)} points kept, {third} seen in another view')
    print(f'Fisheye reprojection RMSE: {rmse:.3f} px')
    saveTable([{
        'image_world': names[i], 'image_2': names[j], 'candidate_tracks': len(shared),
        'removed_behind': (~front).sum(), 'removed_residual': (~accurate).sum(),
        'removed_angle': (accurate & ~keep).sum(), 'map_points': len(trackIds),
        'points_seen_in_3+_images': third,
        'median_residual_centre_px': round(np.median(error[keep]) * K[0, 0], 3),
        'median_residual_deg': round(np.degrees(np.median(error[keep])), 4),
        'median_tri_angle_deg': round(np.median(angle[keep]), 2),
        'median_reprojection_px': round(np.median(errors), 3),
        'reprojection_rmse_px': round(rmse, 3),
    }], cfg.MAP_TABLES_DIR / 's07_triangulation.csv')

    images = {k: s01_dataset.loadImage(ds['paths'][k]) for k in (i, j)}
    pu.plotMap(X_w, candidates[:, ~keep], angle[keep], poses, names, OUT_DIR / 'map3D.png')
    pu.plotReprojection(X_w, poses, indices, xData, images, K, D, names, OUT_DIR / 'reprojection.png')
    pu.finish(show)


def load():
    return {'X_w': np.loadtxt(OUT_DIR / 'X_w.txt', ndmin=2),
            'trackIds': np.loadtxt(OUT_DIR / 'trackIds.txt', dtype=int, ndmin=1)}


if __name__ == '__main__':
    run(show=True)
