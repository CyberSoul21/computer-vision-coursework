"""Extract SuperPoint features once and match every image pair with LightGlue."""
import itertools
import time

import numpy as np

import config as cfg
import plotUtils as pu
import s01_dataset
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s02_matching')
KP_DIR = OUT_DIR / 'keypoints'
MATCH_DIR = OUT_DIR / 'matches'


def selectDevice():
    """
    GPU only if this torch build has kernels for it (e.g. torch +cu128 reports
    cuda as available on a GTX 1050 Ti, sm_61, but cannot run on it).
    """
    import torch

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
def extractFeatures(images, extractor, device):
    """
    SuperPoint on each image.
     -output:
         feats: list of LightGlue feature dicts (batched, on device), one per image.
         xData: list of (3xN) homogeneous keypoints in full-resolution pixels.
    """
    from lightglue.utils import numpy_image_to_torch, rbd

    feats, xData = [], []
    for img in images:
        f = extractor.extract(numpy_image_to_torch(img).to(device), resize=cfg.SP_RESIZE)
        kp = rbd(f)['keypoints'].cpu().numpy().T                # 2xN
        feats.append(f)
        xData.append(np.vstack((kp, np.ones((1, kp.shape[1])))))
    return feats, xData


def matchAllPairs(feats, matcher):
    """
    LightGlue on every pair i < j.
     -output:
         matches: dict (i, j) -> {'idx': (Kx2) keypoint indices [idx_i, idx_j],
                                  'score': (K,) match confidence}
    """
    from lightglue.utils import rbd

    matches = {}
    for i, j in itertools.combinations(range(len(feats)), 2):
        out = rbd(matcher({'image0': feats[i], 'image1': feats[j]}))
        matches[(i, j)] = {'idx': out['matches'].cpu().numpy().astype(int),
                           'score': out['scores'].cpu().numpy()}
    return matches


def matchCountMatrix(matches, n):
    """(n x n) symmetric matrix with the number of matches of each pair."""
    C = np.zeros((n, n), int)
    for (i, j), m in matches.items():
        C[i, j] = C[j, i] = len(m['idx'])
    return C


def run(show=False):
    # Later steps can read the saved features without loading the models.
    import torch
    from lightglue import LightGlue, SuperPoint

    ds = s01_dataset.load()
    images, names = ds['images'], ds['names']
    n = len(images)

    device = selectDevice()
    print(f'Device: {device}')
    extractor = SuperPoint(max_num_keypoints=cfg.SP_MAX_KEYPOINTS,
                           detection_threshold=cfg.SP_DETECTION_THRESHOLD).eval().to(device)
    matcher = LightGlue(features='superpoint',
                        filter_threshold=cfg.LG_FILTER_THRESHOLD).eval().to(device)

    with torch.inference_mode():
        t0 = time.perf_counter()
        feats, xData = extractFeatures(images, extractor, device)
        tExtract = time.perf_counter() - t0

        t0 = time.perf_counter()
        matches = matchAllPairs(feats, matcher)
        tMatch = time.perf_counter() - t0

    saveResults(names, xData, matches)
    C = matchCountMatrix(matches, n)
    print(f'{len(matches)} pairs, {tExtract:.1f} s extraction, {tMatch:.1f} s matching')
    print(f'Old vs new matches: {C[0, 1:]}')

    # Figures
    pu.plotKeypoints(images, names, xData, OUT_DIR / 'keypoints.png')
    pu.plotMatchCounts(C, names, OUT_DIR / 'matchCounts.png')
    for j in np.argsort(-C[0, 1:])[:3] + 1:      # 3 new images with most matches to old
        idx = matches[(0, j)]['idx']
        pu.plotMatches(images[0], images[j], xData[0][:, idx[:, 0]], xData[j][:, idx[:, 1]],
                    f'{names[0]} - {names[j]}: {len(idx)} matches',
                    OUT_DIR / f'matches_0_{j}.png')
    pu.finish(show)


def saveResults(names, xData, matches):
    """Store full-resolution pixels and stable indices for the later tracks."""
    KP_DIR.mkdir(exist_ok=True)
    MATCH_DIR.mkdir(exist_ok=True)
    for i, x in enumerate(xData):
        np.savetxt(KP_DIR / f'x{i}Data.txt', x)
    for (i, j), m in matches.items():
        np.savetxt(MATCH_DIR / f'matches_{i}_{j}.txt',
                   np.column_stack((m['idx'], m['score'])), fmt='%d %d %.4f')

    saveTable([{'image': names[i], 'keypoints': x.shape[1]} for i, x in enumerate(xData)],
              cfg.TABLES_DIR / 's02_keypoints.csv')
    saveTable([{'i': i, 'j': j, 'image_i': names[i], 'image_j': names[j],
                'matches': len(m['idx']),
                'mean_score': round(float(m['score'].mean()), 3) if len(m['idx']) else 0}
               for (i, j), m in matches.items()],
              cfg.TABLES_DIR / 's02_matches.csv')


def loadKeypoints():
    n = len(s01_dataset.imageList())
    return [np.loadtxt(KP_DIR / f'x{i}Data.txt', ndmin=2) for i in range(n)]


def load():
    xData = loadKeypoints()
    n = len(xData)
    matches = {}
    for i, j in itertools.combinations(range(n), 2):
        f = MATCH_DIR / f'matches_{i}_{j}.txt'
        m = np.loadtxt(f, ndmin=2) if f.stat().st_size > 0 else np.zeros((0, 3))
        matches[(i, j)] = {'idx': m[:, :2].astype(int), 'score': m[:, 2]}
    return {'xData': xData, 'matches': matches}


if __name__ == '__main__':
    run(show=True)
