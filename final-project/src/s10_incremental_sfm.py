"""Incremental fisheye SfM: register a camera, triangulate tracks and refine the map."""
import numpy as np

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
import s05_feature_tracks
import s08_bundle_adjustment
import s09_pose_estimation
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s10_incremental_sfm', cfg.MAP_DIR)


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    rays = s03_unprojection.load()['v']
    tracks = s05_feature_tracks.load()
    scene = s08_bundle_adjustment.load()
    camera = s09_pose_estimation.load()

    # Start with the two optimised cameras and add the third pose.
    i, j = scene['initPair']
    k = camera['cameraIdx']
    poses = scene['T_w_c'].copy()
    poses[k] = camera['T_w_c']
    ids = scene['trackIds']

    # Store only verified observations. Rows are track IDs, columns are image IDs.
    observations = np.full_like(tracks, -1)
    observations[ids, i] = tracks[ids, i]
    observations[ids, j] = tracks[ids, j]
    inliers = camera['trackIds'][camera['inliers']]
    observations[inliers, k] = tracks[inliers, k]

    # 10A: expand the initial pair with the validated third camera.
    xData = s02_matching.loadKeypoints()
    maxError = cfg.TRI_MAX_RESIDUAL_PX / ds['K'][0, 0]
    X_w, trackIds, count = expandMap(k, poses, scene['X_w'], ids, observations,
                                     tracks, rays, maxError)
    X_new = X_w[:, len(ids):]
    saveMap(OUT_DIR / 'beforeBA', poses, X_w, trackIds, observations)
    saveTable([{
        'camera': ds['names'][k], 'initial_points': len(ids), 'pose_inliers': len(inliers),
        'candidate_tracks': count, 'new_points': X_new.shape[1],
        'total_points': len(trackIds)
    }], cfg.MAP_TABLES_DIR / 's10_map_expansion.csv')

    print(f"{ds['names'][k]}: added {X_new.shape[1]} of {count} candidate tracks")
    print(f'Map: {len(ids)} -> {len(trackIds)} points')
    pu.plotMapExpansion(scene['X_w'], X_new, poses, ds['names'], OUT_DIR / 'mapExpansion.png')
    # 10B: the first two poses retain their roles as world and scale anchors.
    poses, X_w, stats, before, after = refineMap(
        poses, X_w, trackIds, observations, ds, rays, xData
    )
    saveMap(OUT_DIR / 'afterBA', poses, X_w, trackIds, observations)
    saveTable([stats], cfg.MAP_TABLES_DIR / 's10_bundle_adjustment.csv')
    pu.plotBAErrors(before, after, OUT_DIR / 'reprojectionErrors.png',
                    title='Three-camera bundle adjustment')
    pu.plotOptimisedMap(X_w, poses, ds['names'], OUT_DIR / 'mapAfterBA.png')

    # 10C: reconsider failed cameras only after the map has changed.
    history = [stats]
    attempts = []
    remaining = [c for c in np.flatnonzero(~ds['isOld'])
                 if c not in poses and np.any(tracks[:, c] >= 0)]
    while remaining:
        counts = (tracks[trackIds] >= 0).sum(axis=0)
        for k in sorted(remaining, key=lambda c: -counts[c]):
            row = {'cameras_before': len(poses), 'image': ds['names'][k],
                   'matches': counts[k], 'inliers': 0, 'status': 'too few matches'}
            attempts.append(row)
            if counts[k] < cfg.PNP_MIN_INLIERS:
                continue

            idx = tracks[trackIds, k]
            visible = idx >= 0
            kp = idx[visible]
            try:
                result = fs.estimatePose(X_w[:, visible], xData[k][:, kp], rays[k][:, kp],
                                         ds['K'], ds['D'], cfg.PNP_THRESHOLD_PX,
                                         cfg.PNP_MAX_ATTEMPTS, cfg.SEED)
            except RuntimeError as error:
                row['status'] = str(error)
                continue
            row['status'] = 'insufficient pose support'
            if result is None:
                continue
            pose, mask, _, _ = result
            row['inliers'] = mask.sum()
            if mask.sum() < cfg.PNP_MIN_INLIERS:
                continue

            # Work on a copy until the new map passes joint optimisation.
            trial = observations.copy()
            accepted = trackIds[visible][mask]
            trial[accepted, k] = tracks[accepted, k]
            trialPoses = {**poses, k: pose}
            points, ids, _ = expandMap(k, trialPoses, X_w, trackIds, trial,
                                       tracks, rays, maxError)
            try:
                refined, points, stats, _, _ = refineMap(
                    trialPoses, points, ids, trial, ds, rays, xData
                )
            except RuntimeError as error:
                row['status'] = str(error)
                continue

            poses, X_w, trackIds, observations = refined, points, ids, trial
            remaining.remove(k)
            row['status'] = 'registered'
            history.append(stats)
            print(f"Added {ds['names'][k]}: {len(poses)} cameras, {len(ids)} points")
            break
        else:
            break  # No camera passed in this round.

    # Final global BA: remove observations that drifted outside the pixel tolerance.
    for c, T in poses.items():
        idx = observations[trackIds, c]
        cols = np.flatnonzero(idx >= 0)
        X_c = cvl.invert_transform(T) @ X_w[:, cols]
        predicted = cvl.kannalaBrandtProjection(X_c, ds['K'], ds['D'])
        errors = np.linalg.norm(predicted[:2] - xData[c][:2, idx[cols]], axis=0)
        rejected = cols[errors >= cfg.PNP_THRESHOLD_PX]
        observations[trackIds[rejected], c] = -1

    # A point still needs observations in two cameras.
    keep = (observations[trackIds] >= 0).sum(axis=1) >= 2
    observations[trackIds[~keep]] = -1
    X_w, trackIds = X_w[:, keep], trackIds[keep]
    poses, X_w, final, before, after = refineMap(
        poses, X_w, trackIds, observations, ds, rays, xData
    )
    saveTable([final], cfg.MAP_TABLES_DIR / 's10_final_ba.csv')
    pu.plotBAErrors(before, after, OUT_DIR / 'finalErrors.png', title='Final global adjustment')
    saveMap(OUT_DIR, poses, X_w, trackIds, observations)
    if attempts:
        saveTable(attempts, cfg.MAP_TABLES_DIR / 's10_registration.csv')
    saveTable(history, cfg.MAP_TABLES_DIR / 's10_reconstruction.csv')
    pu.plotOptimisedMap(X_w, poses, ds['names'], OUT_DIR / 'reconstruction.png')
    pu.plotReconstructionProgress(history, OUT_DIR / 'reconstructionProgress.png')
    print('Registered:', list(map(int, poses)))
    print('Unregistered in filtered graph:', list(map(int, remaining)))
    pu.finish(show)


def expandMap(k, poses, X_w, ids, observations, tracks, rays, maxError):
    """Triangulate unused tracks seen in the new camera and another registered view."""
    shared = (tracks[:, k] >= 0) & ((tracks[:, list(poses)] >= 0).sum(axis=1) >= 2)
    shared[ids] = False
    candidates = np.flatnonzero(shared)
    X_new, newIds = fs.triangulateNewPoints(
        tracks, candidates, poses, rays, maxError, cfg.MIN_TRI_ANGLE_DEG
    )
    for c in poses:
        observations[newIds, c] = tracks[newIds, c]
    return np.hstack((X_w, X_new)), np.concatenate((ids, newIds)), len(candidates)


def refineMap(poses, X_w, trackIds, observations, ds, rays, xData):
    """Jointly optimise all registered cameras and their verified observations."""
    views = []
    for k in poses:
        idx = observations[trackIds, k]
        cols = np.flatnonzero(idx >= 0)
        views.append((cols, xData[k][:2, idx[cols]]))

    refined, points, r0, r1 = fs.bundleAdjustmentFisheyeNViews(
        list(poses.values()), X_w, views, ds['K'], ds['D']
    )
    refined = dict(zip(poses, refined))

    for k, (cols, _) in zip(poses, views):
        idx = observations[trackIds[cols], k]
        X_c = cvl.invert_transform(refined[k]) @ points[:, cols]
        if not fs.positiveDepth(X_c, rays[k][:, idx]).all():
            raise RuntimeError(f'Invalid point depth in camera {k} after BA.')

    before = np.linalg.norm(r0, axis=1)
    after = np.linalg.norm(r1, axis=1)
    rmse0 = np.sqrt(np.mean(before**2))
    rmse1 = np.sqrt(np.mean(after**2))
    print(f'{len(after)} observations, reprojection RMSE: {rmse0:.3f} -> {rmse1:.3f} px')
    stats = {
        'cameras': len(poses), 'points': len(trackIds), 'observations': len(after),
        'rmse_before_px': round(rmse0, 4), 'rmse_after_px': round(rmse1, 4),
        'median_before_px': round(np.median(before), 4),
        'median_after_px': round(np.median(after), 4),
        'max_after_px': round(after.max(), 4)
    }
    return refined, points, stats, before, after


def saveMap(folder, poses, X_w, trackIds, observations):
    folder.mkdir(exist_ok=True)
    for c, T in poses.items():
        np.savetxt(folder / f'T_w_c{c}.txt', T)
    np.savetxt(folder / 'registeredCameras.txt', list(poses), fmt='%d')
    np.savetxt(folder / 'X_w.txt', X_w)
    np.savetxt(folder / 'trackIds.txt', trackIds, fmt='%d')
    np.savetxt(folder / 'observations.txt', observations, fmt='%d')


def load(folder=OUT_DIR):
    cameras = np.loadtxt(folder / 'registeredCameras.txt', dtype=int)
    return {
        'T_w_c': {k: np.loadtxt(folder / f'T_w_c{k}.txt') for k in cameras},
        'X_w': np.loadtxt(folder / 'X_w.txt', ndmin=2),
        'trackIds': np.loadtxt(folder / 'trackIds.txt', dtype=int, ndmin=1),
        'observations': np.loadtxt(folder / 'observations.txt', dtype=int, ndmin=2)
    }


if __name__ == '__main__':
    run(show=True)
