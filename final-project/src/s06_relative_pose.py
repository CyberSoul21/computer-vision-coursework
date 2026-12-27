"""Select the pose with most positive depths. Camera 1 defines the world."""
import numpy as np

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s03_unprojection
import s04_essential_matrix
import s04b_view_graph
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s06_relative_pose', cfg.MAP_DIR)


def rotationAngle(R):
    """Rotation angle (deg) of a rotation matrix."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, names = ds['K'], ds['names']
    v = s03_unprojection.load()['v']
    pair = cfg.INITIAL_PAIR_OVERRIDE
    if pair is None:
        pair = s04b_view_graph.loadInitialPair()
    else:
        if pair not in s04b_view_graph.loadInliers():
            raise ValueError(f'Pair {pair} was not retained by step 04b.')
        # Apply the same inlier and parallax requirements to the requested pair.
        s04b_view_graph.chooseInitialPair([pair], s04_essential_matrix.currentPairs())
    i0, j0 = pair
    E, idx = s04_essential_matrix.loadPair(i0, j0)
    v1, v2 = v[i0][:, idx[:, 0]], v[j0][:, idx[:, 1]]

    best, candidates = fs.recoverPoseFromRays(E, v1, v2)
    T_21, X, inFront = candidates[best]
    if not inFront.any():
        raise ValueError('No initial point is in front of both cameras.')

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
    c2 = T_w_c2[:3, 3]
    axisAngle = float(np.degrees(np.arccos(np.clip(abs(c2[2]), 0, 1))))

    saveTable([{'candidate': k, 'rotation_deg': round(rotationAngle(T[:3, :3]), 2),
                'tx': round(T[0, 3], 4), 'ty': round(T[1, 3], 4), 'tz': round(T[2, 3], 4),
                'in_front': int(f.sum()), 'inliers': len(f), 'chosen': k == best}
               for k, (T, _, f) in enumerate(candidates)],
              cfg.MAP_TABLES_DIR / 's06_candidates.csv')
    saveTable([{'image_world': names[i0], 'image_2': names[j0], 'inliers': len(inFront),
                'in_front': int(inFront.sum()),
                'rotation_deg': round(rotationAngle(T_21[:3, :3]), 2),
                'centre2_x': round(c2[0], 4), 'centre2_y': round(c2[1], 4), 'centre2_z': round(c2[2], 4),
                'baseline_vs_optical_axis_deg': round(axisAngle, 1),
                'median_tri_angle_deg': round(float(np.median(triAng)), 2),
                f'tri_angle_below_{cfg.LOW_TRI_ANGLE_DEG}deg_%':
                    round(100 * float(np.mean(triAng < cfg.LOW_TRI_ANGLE_DEG)), 1),
                'median_residual_deg': round(float(np.degrees(np.median(res))), 4),
                'median_residual_centre_px': round(float(np.median(res) * K[0, 0]), 2)}],
              cfg.MAP_TABLES_DIR / 's06_relative_pose.csv')
    print(f'World: {names[i0]}, baseline to {names[j0]} = 1')
    print(f'Candidate {best}: {inFront.sum()}/{len(inFront)} positive depths')
    print(f'Median triangulation angle: {np.median(triAng):.2f} deg')

    pu.plotCandidates(candidates, best, names, i0, j0, OUT_DIR / 'candidates.png')
    pu.plotInitialPair(Xf, T_w_c1, T_w_c2, triAng, names, i0, j0, OUT_DIR / 'initialPair3D.png')
    pu.finish(show)


def load():
    """
    Read the step 6 output.
     -output: dict with
         initPair: (i0, j0), i0 = world camera
         T_w_c:    dict image index -> (4x4) pose in the world frame (only i0 and j0)
    """
    i0, j0 = cfg.INITIAL_PAIR_OVERRIDE or s04b_view_graph.loadInitialPair()
    return {'initPair': (i0, j0),
            'T_w_c': {k: np.loadtxt(OUT_DIR / f'T_w_c{k}.txt') for k in (i0, j0)}}


if __name__ == '__main__':
    run(show=True)
