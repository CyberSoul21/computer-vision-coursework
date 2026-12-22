"""
s06_relative_pose.py - Step 6: relative pose of the initial pair and world frame.

The initial pair (i0, j0) chosen in step 4 is read from s04 (nothing hard-coded).
    1. cvl.decomposeEssential(E) -> 4 candidates T_c(j0)_c(i0), ||t|| = 1 (Lab 2/3)
    2. ray cheirality (fs.recoverPoseFromRays): triangulate the inlier rays for each
       candidate (Lab 5 triangulateRaysPlanes) and keep the one with most points in
       front of both cameras (dot(X_c, v) > 0)
    3. WORLD FRAME: camera i0 (T_w_c(i0) = I), scale: baseline i0-j0 = 1
Quality without ground truth: votes of the 4 candidates, triangulation angles,
angular residuals. The 3D points are only used to choose and to plot: the map
points (tracks) are triangulated in step 7.

Output: results/s06_relative_pose/
    T_w_c<i0>.txt, T_w_c<j0>.txt   (4x4) poses of the initial pair in the world frame
    candidates.png                  the 4 candidates (green: in front, red: behind)
    initialPair3D.png               the chosen solution: cameras and points
    results/tables/s06_candidates.csv, s06_relative_pose.csv
"""
import csv
import numpy as np
import matplotlib.pyplot as plt

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s03_unprojection
import s04_essential_matrix

OUT_DIR = cfg.stepDir('s06_relative_pose')


def rotationAngle(R):
    """Rotation angle (deg) of a rotation matrix."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


# ======================================================================
# Figures
# ======================================================================
def setAxes3D(ax, X, T_list):
    """Equal axes around the cameras and the central PLOT_PERCENTILE % of the points."""
    p = (100 - cfg.PLOT_PERCENTILE) / 2
    P = np.hstack([X[:3]] + [T[:3, 3:4] for T in T_list]) if X.shape[1] else \
        np.hstack([T[:3, 3:4] for T in T_list])
    lo, hi = np.percentile(P, p, axis=1), np.percentile(P, 100 - p, axis=1)
    c, r = (lo + hi) / 2, max((hi - lo).max() / 2, 1.0)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')


def plotCandidates(candidates, best, names, i0, j0, fileName):
    fig = plt.figure(figsize=(12, 10))
    for k, (T, X, inFront) in enumerate(candidates):
        ax = fig.add_subplot(2, 2, k + 1, projection='3d')
        T_w_c2 = cvl.invert_transform(T)
        pu.drawRefSystem(ax, np.eye(4), '-', names[i0])
        pu.drawRefSystem(ax, T_w_c2, '-', names[j0])
        ax.scatter(*X[:3, inFront], s=4, c='g')
        ax.scatter(*X[:3, ~inFront], s=4, c='r')
        setAxes3D(ax, X, [np.eye(4), T_w_c2])
        ax.set_title(f'candidate {k}: {inFront.sum()}/{len(inFront)} in front'
                     + ('  <- chosen' if k == best else ''), fontsize=10)
    fig.suptitle('Essential matrix: 4 candidate poses (green: in front of both cameras, red: behind)')
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotInitialPair(X, T_w_c1, T_w_c2, triAng, names, i0, j0, fileName):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    pu.drawRefSystem(ax, T_w_c1, '-', names[i0] + ' (world)')
    pu.drawRefSystem(ax, T_w_c2, '-', names[j0])
    sc = ax.scatter(*X[:3], s=5, c=triAng, cmap='viridis')
    fig.colorbar(sc, ax=ax, shrink=0.6, label='triangulation angle (deg)')
    setAxes3D(ax, X, [T_w_c1, T_w_c2])
    ax.set_title(f'Initial pair {names[i0]} - {names[j0]}: {X.shape[1]} points (baseline = 1)')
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
    K, names = ds['K'], ds['names']
    v = s03_unprojection.load()['v']
    s04 = s04_essential_matrix.load()
    i0, j0 = s04['initPair']
    idx = s04['inliers'][(i0, j0)]
    v1, v2 = v[i0][:, idx[:, 0]], v[j0][:, idx[:, 1]]

    # ---- pose: 4 candidates + ray cheirality
    T_21, X, inFront, candidates = fs.recoverPoseFromRays(s04['E'][(i0, j0)], v1, v2)
    best = next(k for k, c in enumerate(candidates) if c[0] is T_21)

    # ---- world frame: camera i0, baseline = 1
    T_w_c1 = np.eye(4)
    T_w_c2 = cvl.invert_transform(T_21)
    np.savetxt(OUT_DIR / f'T_w_c{i0}.txt', T_w_c1)
    np.savetxt(OUT_DIR / f'T_w_c{j0}.txt', T_w_c2)

    # ---- quality (points in front only)
    Xf = X[:, inFront]
    triAng = fs.triangulationAngles(Xf, T_w_c1, T_w_c2)
    res = np.concatenate([fs.angularResiduals(Xf, T_w_c1, v1[:, inFront]),
                          fs.angularResiduals(Xf, T_w_c2, v2[:, inFront])])
    c2 = T_w_c2[:3, 3]                                     # centre of camera j0 (unit)
    axisAngle = float(np.degrees(np.arccos(np.clip(abs(c2[2]), 0, 1))))
    depth = np.linalg.norm(Xf[:3], axis=0)

    # ---- tables
    saveTable([{'candidate': k, 'rotation_deg': round(rotationAngle(T[:3, :3]), 2),
                'tx': round(T[0, 3], 4), 'ty': round(T[1, 3], 4), 'tz': round(T[2, 3], 4),
                'in_front': int(f.sum()), 'inliers': len(f), 'chosen': k == best}
               for k, (T, _, f) in enumerate(candidates)],
              cfg.TABLES_DIR / 's06_candidates.csv')
    saveTable([{'image_world': names[i0], 'image_2': names[j0], 'inliers': len(inFront),
                'in_front': int(inFront.sum()),
                'rotation_deg': round(rotationAngle(T_21[:3, :3]), 2),
                'centre2_x': round(c2[0], 4), 'centre2_y': round(c2[1], 4), 'centre2_z': round(c2[2], 4),
                'baseline_vs_optical_axis_deg': round(axisAngle, 1),
                'median_tri_angle_deg': round(float(np.median(triAng)), 2),
                f'tri_angle_below_{cfg.LOW_TRI_ANGLE_DEG}deg_%':
                    round(100 * float(np.mean(triAng < cfg.LOW_TRI_ANGLE_DEG)), 1),
                'median_residual_deg': round(float(np.degrees(np.median(res))), 4),
                'median_residual_px': round(float(np.median(res) * K[0, 0]), 2)}],
              cfg.TABLES_DIR / 's06_relative_pose.csv')

    # ---- summary
    print(f'Initial pair: {names[i0]} (world) - {names[j0]}, {len(inFront)} inliers')
    print('Candidates (votes = points in front of both cameras):')
    for k, (T, _, f) in enumerate(candidates):
        print(f'  {k}: {f.sum():4d}/{len(f)}  rotation {rotationAngle(T[:3, :3]):7.2f} deg  '
              f't = {np.round(T[:3, 3], 3)}' + ('  <- chosen' if k == best else ''))
    print(f'World frame: camera {names[i0]}, baseline {names[i0]}-{names[j0]} = 1')
    print(f'Camera {names[j0]}: rotation {rotationAngle(T_21[:3, :3]):.2f} deg, centre {np.round(c2, 3)} '
          f'({axisAngle:.1f} deg from the optical axis of {names[i0]})')
    print(f'Triangulation angle: median {np.median(triAng):.2f} deg, '
          f'{100 * np.mean(triAng < cfg.LOW_TRI_ANGLE_DEG):.0f} % below {cfg.LOW_TRI_ANGLE_DEG} deg')
    print(f'Angular residual: median {np.degrees(np.median(res)):.4f} deg '
          f'(~{np.median(res) * K[0, 0]:.2f} px)')
    print(f'Point distance from {names[i0]} (5/50/95 %): {np.round(np.percentile(depth, [5, 50, 95]), 2)}')

    # ---- figures
    plotCandidates(candidates, best, names, i0, j0, OUT_DIR / 'candidates.png')
    plotInitialPair(Xf, T_w_c1, T_w_c2, triAng, names, i0, j0, OUT_DIR / 'initialPair3D.png')
    if show:
        plt.show()
    plt.close('all')


def load():
    """
    Read the step 6 output.
     -output: dict with
         initPair: (i0, j0), i0 = world camera
         T_w_c:    dict image index -> (4x4) pose in the world frame (only i0 and j0)
    """
    i0, j0 = s04_essential_matrix.load()['initPair']
    return {'initPair': (i0, j0),
            'T_w_c': {k: np.loadtxt(OUT_DIR / f'T_w_c{k}.txt') for k in (i0, j0)}}


if __name__ == '__main__':
    run(show=True)
