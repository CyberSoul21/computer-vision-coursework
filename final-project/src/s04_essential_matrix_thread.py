"""Parallel alternative to s04_essential_matrix.py, with the same output files."""
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# Limit BLAS threads before importing NumPy when running this script directly.
if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np

import config as cfg
import plotUtils as pu
import s01_dataset
import s02_matching
import s03_unprojection
import s04_essential_matrix as s04


def estimatePairs(pairs, v, matches, thr):
    """Run the original RANSAC independently for each pair."""
    start = time.perf_counter()
    results = {}
    print(f'{len(pairs)} pairs, {cfg.ESS_WORKERS} workers', flush=True)

    def record(pair, result):
        results[pair] = result
        done = len(results)
        if done == 1 or done % 10 == 0 or done == len(pairs):
            elapsed = time.perf_counter() - start
            remaining = elapsed * (len(pairs) - done) / done
            print(f'{done}/{len(pairs)} pairs | {elapsed:.1f} s elapsed | '
                  f'ETA {remaining:.0f} s', flush=True)

    if cfg.ESS_WORKERS == 1:
        for i, j in pairs:
            v1, v2 = s04.pairRays(v, matches, i, j)
            record((i, j), s04.estimatePair(v1, v2, thr, cfg.SEED))
    else:
        with ProcessPoolExecutor(max_workers=cfg.ESS_WORKERS) as pool:
            jobs = {}
            for i, j in pairs:
                v1, v2 = s04.pairRays(v, matches, i, j)
                job = pool.submit(s04.estimatePair, v1, v2, thr, cfg.SEED)
                jobs[job] = (i, j)
            for job in as_completed(jobs):
                record(jobs[job], job.result())

    # Preserve the original tie-breaking and CSV order regardless of completion order.
    return {pair: results[pair] for pair in pairs}


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    K, D, names = ds['K'], ds['D'], ds['names']
    newIdx = np.flatnonzero(~ds['isOld']).tolist()
    mt = s02_matching.load()
    xData, matches = mt['xData'], mt['matches']
    v = s03_unprojection.load()['v']

    # Convert the centre-pixel tolerance to radians.
    thr = cfg.ESS_THRESHOLD_PX / K[0, 0]
    pairs = list(itertools.combinations(newIdx, 2))
    results = estimatePairs(pairs, v, matches, thr)

    init = s04.chooseInitialPair(results)
    s04.saveResults(results, init, matches, names)
    edges = sum(r['nInliers'] >= cfg.MIN_PAIR_INLIERS for r in results.values())
    print(f'{edges} accepted pairs out of {len(results)}. Initial pair: {init}')

    images = {k: s01_dataset.loadImage(ds['paths'][k]) for k in init}
    pu.plotInlierCounts(results, newIdx, names, s04.OUT_DIR / 'inlierCounts.png')
    i, j = init
    idx = matches[(i, j)]['idx']
    x1, x2 = xData[i][:, idx[:, 0]], xData[j][:, idx[:, 1]]
    r = results[init]
    pu.plotInlierMatches(images[i], images[j], x1, x2, r['inliers'],
                      f'{names[i]} - {names[j]}: {r["nInliers"]}/{r["nMatches"]} inliers',
                      s04.OUT_DIR / 'initPair_matches.png', seed=cfg.SEED)
    inl = r['inliers']
    pu.plotEpipolarCurves(images[i], images[j], x1[:, inl], x2[:, inl],
                       v[i][:, idx[inl, 0]], r['E'], K, D, cfg.N_EPIPOLAR_CURVES,
                       f'Epipolar curves {names[i]} -> {names[j]} (inliers)',
                       s04.OUT_DIR / 'initPair_epipolar.png', seed=cfg.SEED)
    pu.finish(show)


if __name__ == '__main__':
    run(show=True)
