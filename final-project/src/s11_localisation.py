"""Localise the old camera in the fixed s10 world (first camera, unit baseline)."""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
import s10_incremental_sfm
from tableUtils import saveTable


OUT_DIR = cfg.stepDir('s11_localisation', cfg.MAP_DIR)


def correspondences(old, scene, matches):
    """Return one-to-one pairs of old keypoint index and map column."""
    observations = scene['observations'][scene['trackIds']]
    pairs = set()
    for k in scene['T_w_c']:
        columns = {kp: col for col, kp in enumerate(observations[:, k]) if kp >= 0}
        idx = matches[min(old, k), max(old, k)]['idx']
        if old > k:
            idx = idx[:, ::-1]
        for a, b in idx:
            if b in columns:
                pairs.add((a, columns[b]))

    # Repeated evidence counts once. Discard conflicting assignments on either side.
    pixels = Counter(a for a, b in pairs)
    points = Counter(b for a, b in pairs)
    unique = [(a, b) for a, b in sorted(pairs) if pixels[a] == points[b] == 1]
    return np.array(unique, dtype=int).reshape(-1, 2).T


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    old, = np.flatnonzero(ds['isOld'])
    scene = s10_incremental_sfm.load()
    data = s02_matching.load()
    idx, cols = correspondences(old, scene, data['matches'])
    X = scene['X_w'][:, cols]
    x = data['xData'][old][:, idx]
    v = s03_unprojection.load()['v'][old][:, idx]
    K, D = ds['K'], ds['D']

    result = fs.estimatePose(X, x, v, K, D, cfg.PNP_THRESHOLD_PX,
                             cfg.PNP_MAX_ATTEMPTS, cfg.SEED)
    mask = np.zeros(len(idx), dtype=bool)
    rmse = ''
    if result is not None:
        pose, mask, _, errors = result
        rmse = round(np.sqrt(np.mean(errors[mask]**2)), 4)

    accepted = mask.sum() >= cfg.PNP_MIN_INLIERS
    status = 'accepted' if accepted else 'rejected'
    name = ds['names'][old]
    title = f'{name} — {status} ({mask.sum()}/{len(idx)} inliers)'
    print(title)
    saveTable([{
        'image': name, 'candidates': len(idx), 'inliers': mask.sum(),
        'minimum': cfg.PNP_MIN_INLIERS, 'threshold_px': cfg.PNP_THRESHOLD_PX,
        'status': status, 'inlier_rmse_px': rmse
    }], cfg.MAP_TABLES_DIR / 's11_localisation.csv')

    # Always replace the previous result, including after a failed attempt.
    np.savez(OUT_DIR / 'localisation.npz', cameraIdx=old, keypoints=idx,
             trackIds=scene['trackIds'][cols], inliers=mask,
             T_w_c=pose if accepted else np.empty((0, 0)))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(s01_dataset.loadImage(ds['paths'][old]))
    ax.scatter(*x[:2, ~mask], facecolors='none', edgecolors='cyan', label='Outliers')
    ax.scatter(*x[:2, mask], color='lime', marker='+', s=90, label='Candidate inliers')
    ax.set_title(title)
    ax.legend()
    ax.axis('off')
    fig.savefig(OUT_DIR / 'correspondences.png', bbox_inches='tight')
    pu.finish(show)


def load():
    with np.load(OUT_DIR / 'localisation.npz') as data:
        if not data['T_w_c'].size:
            raise RuntimeError('Step 11 rejected the old camera pose.')
        return dict(data)


if __name__ == '__main__':
    run(show=True)
