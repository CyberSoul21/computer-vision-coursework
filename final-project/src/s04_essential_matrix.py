"""Verify new-image pairs with ray-based RANSAC and select the initial pair."""
import contextlib
import csv
import io
import itertools
import time

import numpy as np

import config as cfg
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s04_essential_matrix')
E_DIR = OUT_DIR / 'E'
INL_DIR = OUT_DIR / 'inliers'


def pairRays(v, matches, i, j):
    """Matched rays of pair (i, j): columns of v_i and v_j given by the match indices."""
    idx = matches[(i, j)]['idx']
    return v[i][:, idx[:, 0]], v[j][:, idx[:, 1]]


def estimatePair(v1, v2, thr, seed):
    """
    E + RANSAC of one pair, plus the numbers for the table.
     -output: dict with E, inliers (mask over the matches), nMatches, nInliers,
              residual (median angular residual of the inliers, deg),
              parallax (approximate angular displacement, deg), time (s).
    """
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):       # silence the per-call ransac print
        E, inl = fs.ransacEssentialRays(v1, v2, thr, P=cfg.ESS_RANSAC_P,
                                        maxAttempts=cfg.ESS_MAX_ATTEMPTS, seed=seed)
    dt = time.perf_counter() - t0
    n = int(inl.sum())
    residual = parallax = np.nan
    if n:
        a, b = v1[:, inl], v2[:, inl]
        residual = np.degrees(np.median(fs.essentialResidualsRays(E, a, b)))
        parallax = np.median(fs.parallaxAngles(a, b))  # pure-rotation approximation
    return {'E': E, 'inliers': inl, 'nMatches': v1.shape[1], 'nInliers': n,
            'residual': float(residual), 'parallax': float(parallax), 'time': dt}


def chooseInitialPair(results):
    """Most inliers among the pairs with >= INIT_MIN_INLIERS and parallax >= INIT_MIN_PARALLAX_DEG."""
    minimum = max(cfg.MIN_PAIR_INLIERS, cfg.INIT_MIN_INLIERS)
    cands = [p for p, r in results.items()
             if r['nInliers'] >= minimum and r['parallax'] >= cfg.INIT_MIN_PARALLAX_DEG]
    if not cands:
        raise RuntimeError('No pair satisfies INIT_MIN_INLIERS and INIT_MIN_PARALLAX_DEG '
                           '(see the table and relax them in config.py)')
    return max(cands, key=lambda p: results[p]['nInliers'])


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, D, names = ds['K'], ds['D'], ds['names']
    newIdx = np.flatnonzero(~ds['isOld']).tolist()
    mt = s02_matching.load()
    xData, matches = mt['xData'], mt['matches']
    v = s03_unprojection.load()['v']

    # Convert the centre-pixel tolerance to radians.
    thr = cfg.ESS_THRESHOLD_PX / K[0, 0]
    results = {}
    for i, j in itertools.combinations(newIdx, 2):
        v1, v2 = pairRays(v, matches, i, j)
        results[i, j] = estimatePair(v1, v2, thr, cfg.SEED)

    init = chooseInitialPair(results)
    saveResults(results, init, matches, names)
    edges = sum(r['nInliers'] >= cfg.MIN_PAIR_INLIERS for r in results.values())
    print(f'{edges} accepted pairs out of {len(results)}. Initial pair: {init}')

    images = {k: s01_dataset.loadImage(ds['paths'][k]) for k in init}
    pu.plotInlierCounts(results, newIdx, names, OUT_DIR / 'inlierCounts.png')
    i, j = init
    idx = matches[(i, j)]['idx']
    x1, x2 = xData[i][:, idx[:, 0]], xData[j][:, idx[:, 1]]
    r = results[init]
    pu.plotInlierMatches(images[i], images[j], x1, x2, r['inliers'],
                      f'{names[i]} - {names[j]}: {r["nInliers"]}/{r["nMatches"]} inliers',
                      OUT_DIR / 'initPair_matches.png', seed=cfg.SEED)
    inl = r['inliers']
    pu.plotEpipolarCurves(images[i], images[j], x1[:, inl], x2[:, inl],
                       v[i][:, idx[inl, 0]], r['E'], K, D, cfg.N_EPIPOLAR_CURVES,
                       f'Epipolar curves {names[i]} -> {names[j]} (inliers)',
                       OUT_DIR / 'initPair_epipolar.png', seed=cfg.SEED)
    pu.finish(show)


def saveResults(results, init, matches, names):
    for d in (E_DIR, INL_DIR):
        d.mkdir(exist_ok=True)
    for (i, j), r in results.items():
        if r['E'] is not None:
            np.savetxt(E_DIR / f'E_{i}_{j}.txt', r['E'])
        if r['nInliers'] >= cfg.MIN_PAIR_INLIERS:
            np.savetxt(INL_DIR / f'inliers_{i}_{j}.txt',
                       matches[(i, j)]['idx'][r['inliers']], fmt='%d')
    np.savetxt(OUT_DIR / 'initPair.txt', np.array([init]), fmt='%d')

    saveTable([{'i': i, 'j': j, 'image_i': names[i], 'image_j': names[j],
                'matches': r['nMatches'], 'inliers': r['nInliers'],
                'inlier_%': round(100 * r['nInliers'] / max(r['nMatches'], 1), 1),
                'median_residual_deg': round(r['residual'], 4),
                'median_parallax_deg': round(r['parallax'], 2),
                'graph_edge': r['nInliers'] >= cfg.MIN_PAIR_INLIERS,
                'time_s': round(r['time'], 3)}
               for (i, j), r in results.items()],
              cfg.TABLES_DIR / 's04_essential.csv')


def loadInitialPair():
    return tuple(np.loadtxt(OUT_DIR / 'initPair.txt', dtype=int).tolist())


def currentPairs():
    """The latest CSV determines which files belong to this run."""
    with (cfg.TABLES_DIR / 's04_essential.csv').open() as file:
        return {(int(row['i']), int(row['j'])): row for row in csv.DictReader(file)}


def loadInliers():
    # Keep the original filename order so equal-length tracks keep their IDs.
    files = {INL_DIR / f'inliers_{i}_{j}.txt': (i, j)
             for (i, j), row in currentPairs().items() if row['graph_edge'] == 'True'}
    return {files[f]: np.loadtxt(f, dtype=int, ndmin=2) for f in sorted(files)}


def loadPair(i, j):
    if currentPairs()[i, j]['graph_edge'] != 'True':
        raise ValueError(f'Pair {i}, {j} was rejected by the latest RANSAC run.')
    E = np.loadtxt(E_DIR / f'E_{i}_{j}.txt')
    idx = np.loadtxt(INL_DIR / f'inliers_{i}_{j}.txt', dtype=int, ndmin=2)
    return E, idx


def load():
    matrices = {(i, j): np.loadtxt(E_DIR / f'E_{i}_{j}.txt')
                for (i, j), row in currentPairs().items() if int(row['inliers']) >= 8}
    return {'initPair': loadInitialPair(), 'E': matrices, 'inliers': loadInliers()}


if __name__ == '__main__':
    run(show=True)
