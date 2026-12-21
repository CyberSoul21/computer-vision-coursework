"""
s02_matching.py - Step 2: feature detection and matching.

SuperPoint keypoints in the 13 images and LightGlue matches for every pair
(13 images -> 78 pairs), as in Lab 3 but computing the matches ourselves
instead of loading them. No filtering here: outliers are handled by RANSAC (step 4).

Output: results/s02_matching/
    keypoints/x<i>Data.txt       (3xN) homogeneous pixel keypoints of image i (i = 0 old)
    matches/matches_<i>_<j>.txt  one row per match: idx_i idx_j score   (i < j)
    keypoints.png                keypoints over each image
    matchCounts.png              13x13 matrix with the number of matches per pair
    matches_0_<j>.png            old image vs the 3 new images with most matches
    results/tables/s02_keypoints.csv, s02_matches.csv
"""
import csv
import time
import itertools
import numpy as np
import matplotlib.pyplot as plt
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch, rbd

import config as cfg
import s01_dataset

OUT_DIR = cfg.stepDir('s02_matching')
KP_DIR = OUT_DIR / 'keypoints'
MATCH_DIR = OUT_DIR / 'matches'


# ======================================================================
# Device
# ======================================================================
def selectDevice():
    """
    GPU only if this torch build has kernels for it (e.g. torch +cu128 reports
    cuda as available on a GTX 1050 Ti, sm_61, but cannot run on it).
    """
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        archs = torch.cuda.get_arch_list()
        # binaries for sm_X0 also run on sm_X1, sm_X2... (same major version)
        if any(a.startswith(f'sm_{major}') and int(a[len(f'sm_{major}'):]) <= minor
               for a in archs):
            return torch.device('cuda')
        print(f'  {torch.cuda.get_device_name(0)} (sm_{major}{minor}) not supported by '
              f'this torch build -> using CPU')
    return torch.device('cpu')


# ======================================================================
# Detection and matching
# ======================================================================
@torch.inference_mode()
def extractFeatures(images, extractor, device):
    """
    SuperPoint on each image.
     -output:
         feats: list of LightGlue feature dicts (batched, on device), one per image.
         xData: list of (3xN) homogeneous keypoints in full-resolution pixels.
    """
    feats, xData = [], []
    for img in images:
        f = extractor.extract(numpy_image_to_torch(img).to(device), resize=cfg.SP_RESIZE)
        kp = rbd(f)['keypoints'].cpu().numpy().T                # 2xN
        feats.append(f)
        xData.append(np.vstack((kp, np.ones((1, kp.shape[1])))))
    return feats, xData


@torch.inference_mode()
def matchAllPairs(feats, matcher):
    """
    LightGlue on every pair i < j.
     -output:
         matches: dict (i, j) -> {'idx': (Kx2) keypoint indices [idx_i, idx_j],
                                  'score': (K,) match confidence}
    """
    matches = {}
    for i, j in itertools.combinations(range(len(feats)), 2):
        out = rbd(matcher({'image0': feats[i], 'image1': feats[j]}))
        matches[(i, j)] = {'idx': out['matches'].cpu().numpy().astype(int),
                           'score': out['scores'].cpu().numpy()}
    return matches


# ======================================================================
# Outputs
# ======================================================================
def plotKeypoints(images, names, xData, fileName):
    """Grid with the keypoints of every image (to see where they fall)."""
    nCols = 5
    nRows = int(np.ceil(len(images) / nCols))
    fig, axs = plt.subplots(nRows, nCols, figsize=(3.2*nCols, 2.6*nRows))
    for ax in axs.ravel():
        ax.axis('off')
    for ax, img, name, x in zip(axs.ravel(), images, names, xData):
        ax.imshow(img)
        ax.plot(x[0], x[1], 'g.', markersize=1)
        ax.set_title(f'{name}: {x.shape[1]} kp', fontsize=9)
    fig.suptitle('SuperPoint keypoints')
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def matchCountMatrix(matches, n):
    """(n x n) symmetric matrix with the number of matches of each pair."""
    C = np.zeros((n, n), int)
    for (i, j), m in matches.items():
        C[i, j] = C[j, i] = len(m['idx'])
    return C


def plotMatchCounts(C, names, fileName):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(C, cmap='viridis')
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, C[i, j], ha='center', va='center', fontsize=7,
                        color='w' if C[i, j] < C.max() / 2 else 'k')
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title('LightGlue matches per pair (row/column 0 = old image)')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotMatches(img1, img2, x1, x2, title, fileName, maxLines=300, seed=0):
    """Both images side by side with lines between matched keypoints."""
    W = img1.shape[1]
    sel = np.arange(x1.shape[1])
    if sel.size > maxLines:      # draw a random subset so the figure stays readable
        sel = np.random.default_rng(seed).choice(sel, maxLines, replace=False)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.imshow(np.hstack((img1, img2)))
    for k in sel:
        ax.plot([x1[0, k], x2[0, k] + W], [x1[1, k], x2[1, k]], '-', lw=0.6)
    ax.plot(x1[0], x1[1], 'y.', markersize=2)
    ax.plot(x2[0] + W, x2[1], 'y.', markersize=2)
    ax.set_title(title)
    ax.axis('off')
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
    images, names = ds['images'], ds['names']
    n = len(images)

    device = selectDevice()
    print(f'Device: {device}')
    extractor = SuperPoint(max_num_keypoints=cfg.SP_MAX_KEYPOINTS,
                           detection_threshold=cfg.SP_DETECTION_THRESHOLD).eval().to(device)
    matcher = LightGlue(features='superpoint',
                        filter_threshold=cfg.LG_FILTER_THRESHOLD).eval().to(device)

    t0 = time.perf_counter()
    feats, xData = extractFeatures(images, extractor, device)
    tExtract = time.perf_counter() - t0

    t0 = time.perf_counter()
    matches = matchAllPairs(feats, matcher)
    tMatch = time.perf_counter() - t0

    # ---- save (txt like the labs)
    KP_DIR.mkdir(exist_ok=True)
    MATCH_DIR.mkdir(exist_ok=True)
    for i, x in enumerate(xData):
        np.savetxt(KP_DIR / f'x{i}Data.txt', x)
    for (i, j), m in matches.items():
        np.savetxt(MATCH_DIR / f'matches_{i}_{j}.txt',
                   np.column_stack((m['idx'], m['score'])), fmt='%d %d %.4f')

    # ---- tables
    saveTable([{'image': names[i], 'keypoints': x.shape[1]} for i, x in enumerate(xData)],
              cfg.TABLES_DIR / 's02_keypoints.csv')
    saveTable([{'i': i, 'j': j, 'image_i': names[i], 'image_j': names[j],
                'matches': len(m['idx']),
                'mean_score': round(float(m['score'].mean()), 3) if len(m['idx']) else 0}
               for (i, j), m in matches.items()],
              cfg.TABLES_DIR / 's02_matches.csv')

    # ---- summary
    C = matchCountMatrix(matches, n)
    pairCounts = C[np.triu_indices(n, 1)]
    print(f'Keypoints per image: {min(x.shape[1] for x in xData)} - '
          f'{max(x.shape[1] for x in xData)}')
    print(f'Matches per pair: min {pairCounts.min()}, median {int(np.median(pairCounts))}, '
          f'max {pairCounts.max()}')
    print('Old image vs new images:')
    for j in range(1, n):
        print(f'  {names[0]} - {names[j]:<10} {C[0, j]:5d} matches')
    print(f'Extraction {tExtract:.1f} s ({tExtract/n:.2f} s/image), '
          f'matching {tMatch:.1f} s ({tMatch/len(matches):.2f} s/pair)')

    # ---- figures
    plotKeypoints(images, names, xData, OUT_DIR / 'keypoints.png')
    plotMatchCounts(C, names, OUT_DIR / 'matchCounts.png')
    for j in np.argsort(-C[0, 1:])[:3] + 1:      # 3 new images with most matches to old
        idx = matches[(0, j)]['idx']
        plotMatches(images[0], images[j], xData[0][:, idx[:, 0]], xData[j][:, idx[:, 1]],
                    f'{names[0]} - {names[j]}: {len(idx)} matches',
                    OUT_DIR / f'matches_0_{j}.png')
    if show:
        plt.show()
    plt.close('all')


def load():
    """
    Read the step 2 output.
     -output: dict with
         xData:   list of (3xN_i) homogeneous keypoints, one per image.
         matches: dict (i, j) -> {'idx': (Kx2) int, 'score': (K,)}, i < j.
    """
    imageList = np.loadtxt(s01_dataset.OUT_DIR / 'imageList.txt', dtype=str, ndmin=2)
    n = len(imageList)
    xData = [np.loadtxt(KP_DIR / f'x{i}Data.txt', ndmin=2) for i in range(n)]

    matches = {}
    for i, j in itertools.combinations(range(n), 2):
        f = MATCH_DIR / f'matches_{i}_{j}.txt'
        m = np.loadtxt(f, ndmin=2) if f.stat().st_size > 0 else np.zeros((0, 3))
        matches[(i, j)] = {'idx': m[:, :2].astype(int), 'score': m[:, 2]}
    return {'xData': xData, 'matches': matches}


if __name__ == '__main__':
    run(show=True)
