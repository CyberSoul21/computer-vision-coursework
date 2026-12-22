"""
s07_triangulation.py - Step 7: initial map from the initial pair.

Every track seen by both cameras of the initial pair (i0, j0) is triangulated with
the poses of step 6 (fs.triangulateRaysPlanesN: N-view version of Lab 5
triangulateRaysPlanes; with two cameras it is exactly the lab method).
A point is kept only if:
    - it is in front along its ray in both cameras          (cheirality)
    - its angular residual is < TRI_MAX_RESIDUAL_PX in both  (wrong matches)
    - its triangulation angle is >= MIN_TRI_ANGLE_DEG        (depth well conditioned)
The MAP is stored as:
    X_w.txt       (4xM) homogeneous 3D points in the world frame (camera i0, baseline 1)
    trackIds.txt  (M,)  row of tracks.txt of each point
    observations of point m in camera k: tracks[trackIds[m], k] (if >= 0 and k registered)
Steps 8-11 refine and extend this map.

Output: results/s07_triangulation/
    X_w.txt, trackIds.txt
    map3D.png          cameras + kept points (coloured by triangulation angle), rejected in grey
    reprojection.png   observed keypoints vs KB projection of their 3D points (i0 and j0)
    results/tables/s07_triangulation.csv
"""
import csv
import numpy as np
import matplotlib.pyplot as plt

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
import s05_feature_tracks
import s06_relative_pose
from s06_relative_pose import setAxes3D

OUT_DIR = cfg.stepDir('s07_triangulation')


# ======================================================================
# Figures
# ======================================================================
def plotMap(X, Xrej, triAng, T_w_c, names, fileName):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    for k, T in T_w_c.items():
        pu.drawRefSystem(ax, T, '-', names[k])
    if Xrej.shape[1]:
        ax.scatter(*Xrej[:3], s=4, c='lightgrey', label='rejected')
    sc = ax.scatter(*X[:3], s=5, c=triAng, cmap='viridis', label='kept')
    fig.colorbar(sc, ax=ax, shrink=0.6, label='triangulation angle (deg)')
    setAxes3D(ax, X, list(T_w_c.values()))
    ax.set_title(f'Initial map: {X.shape[1]} points, {Xrej.shape[1]} rejected')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotReprojection(X_w, T_w_c, kpIdx, xData, images, K, D, names, fileName):
    """Observed keypoints (circles) vs KB projection of the triangulated points (+)."""
    cams = list(T_w_c)
    fig, axs = plt.subplots(1, len(cams), figsize=(7 * len(cams), 5.5), squeeze=False)
    for ax, k in zip(axs[0], cams):
        x = xData[k][:2, kpIdx[k]]
        xp = cvl.kannalaBrandtProjection(cvl.invert_transform(T_w_c[k]) @ X_w, K, D)[:2]
        ax.imshow(images[k])
        ax.plot(x[0], x[1], 'o', mfc='none', mec='yellow', markersize=6, label='keypoint')
        ax.plot(xp[0], xp[1], '+', color='cyan', markersize=6, label='projected 3D point')
        ax.set_title(names[k])
        ax.axis('off')
    axs[0][0].legend(loc='lower left')
    fig.suptitle('Reprojection of the initial map (Kannala-Brandt)')
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def saveTable(rows, fileName):
    with open(fileName, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


# ======================================================================
# Step
# ======================================================================
def run(show=False):
    ds = s01_dataset.load()
    K, D, names, images = ds['K'], ds['D'], ds['names'], ds['images']
    xData = s02_matching.load()['xData']
    v = s03_unprojection.load()['v']
    tracks = s05_feature_tracks.load()
    s06 = s06_relative_pose.load()
    i0, j0 = s06['initPair']
    cams = [i0, j0]
    T_list = [s06['T_w_c'][k] for k in cams]

    # ---- candidate tracks: seen by both initial cameras
    cand = np.flatnonzero((tracks[:, i0] >= 0) & (tracks[:, j0] >= 0))
    vList, valid = fs.trackRays(tracks, cand, cams, v)

    # ---- triangulation + filters
    X = fs.triangulateRaysPlanesN(vList, T_list, valid)
    inFront, maxRes, maxAng = fs.triangulationQuality(X, vList, T_list, valid)
    thrRes = cfg.TRI_MAX_RESIDUAL_PX / K[0, 0]
    okRes = maxRes < thrRes
    okAng = maxAng >= cfg.MIN_TRI_ANGLE_DEG
    keep = inFront & okRes & okAng
    X_w, trackIds = X[:, keep], cand[keep]

    # ---- save (txt like the labs)
    np.savetxt(OUT_DIR / 'X_w.txt', X_w)
    np.savetxt(OUT_DIR / 'trackIds.txt', trackIds, fmt='%d')

    # ---- table
    nBehind = int((~inFront).sum())
    nRes = int((inFront & ~okRes).sum())
    nAng = int((inFront & okRes & ~okAng).sum())
    nThird = int(((tracks[trackIds] >= 0).sum(axis=1) >= 3).sum())
    resPx = maxRes[keep] * K[0, 0]
    saveTable([{'image_world': names[i0], 'image_2': names[j0], 'candidate_tracks': len(cand),
                'removed_behind': nBehind, 'removed_residual': nRes, 'removed_angle': nAng,
                'map_points': int(keep.sum()), 'points_seen_in_3+_images': nThird,
                'median_residual_px': round(float(np.median(resPx)), 3),
                'median_residual_deg': round(float(np.degrees(np.median(maxRes[keep]))), 4),
                'median_tri_angle_deg': round(float(np.median(maxAng[keep])), 2)}],
              cfg.TABLES_DIR / 's07_triangulation.csv')

    # ---- summary
    print(f'Initial pair {names[i0]} - {names[j0]}: {len(cand)} tracks seen by both')
    print(f'Removed: {nBehind} behind a camera, {nRes} residual >= {cfg.TRI_MAX_RESIDUAL_PX} px, '
          f'{nAng} triangulation angle < {cfg.MIN_TRI_ANGLE_DEG} deg')
    print(f'Map points: {keep.sum()} ({100 * keep.mean():.0f} %), {nThird} also seen in a 3rd image')
    print(f'Residual (largest of the two views): median {np.median(resPx):.2f} px, max {resPx.max():.2f} px')
    print(f'Triangulation angle: median {np.median(maxAng[keep]):.2f} deg')

    # ---- figures
    T_w_c = dict(zip(cams, T_list))
    plotMap(X_w, X[:, ~keep & inFront], maxAng[keep], T_w_c, names, OUT_DIR / 'map3D.png')
    plotReprojection(X_w, T_w_c, {k: tracks[trackIds, k] for k in cams},
                     xData, images, K, D, names, OUT_DIR / 'reprojection.png')
    if show:
        plt.show()
    plt.close('all')


def load():
    """
    Read the step 7 output (initial map).
     -output: dict with
         X_w:      (4xM) homogeneous points in the world frame
         trackIds: (M,) row of tracks.txt of each point
    """
    return {'X_w': np.loadtxt(OUT_DIR / 'X_w.txt', ndmin=2),
            'trackIds': np.loadtxt(OUT_DIR / 'trackIds.txt', dtype=int, ndmin=1)}


if __name__ == '__main__':
    run(show=True)
