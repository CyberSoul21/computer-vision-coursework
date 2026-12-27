"""Keep only the graph edges whose rotations close consistent triplets; choose the initial pair."""
import numpy as np

import config as cfg
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s03_unprojection
import s04_essential_matrix
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s04b_view_graph')


def chooseInitialPair(kept, rows):
    """Same rule as step 04 (most inliers), restricted to the kept edges, lower parallax."""
    minimum = max(cfg.MIN_PAIR_INLIERS, cfg.INIT_MIN_INLIERS)
    cands = [e for e in kept if int(rows[e]['inliers']) >= minimum
             and float(rows[e]['median_parallax_deg']) >= cfg.LOOP_INIT_MIN_PARALLAX_DEG]
    if not cands:
        raise RuntimeError('No kept edge satisfies INIT_MIN_INLIERS and '
                           'LOOP_INIT_MIN_PARALLAX_DEG (relax them in config.py)')
    return max(cands, key=lambda e: (int(rows[e]['inliers']), -e[0], -e[1]))


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    names = ds['names']
    v = s03_unprojection.load()['v']
    rows = s04_essential_matrix.currentPairs()
    edges = sorted(s04_essential_matrix.loadInliers())
    pairs = {e: s04_essential_matrix.loadPair(*e) for e in edges}

    R = fs.relativeRotations(pairs, v)
    loops = fs.tripletLoopErrors(R)
    if not loops:
        raise RuntimeError('The graph has no triplets: loop consistency cannot be checked.')
    kept, nGood = fs.filterViewGraph(edges, loops, cfg.LOOP_MAX_DEG, cfg.LOOP_MIN_TRIPLETS)
    if not kept:
        raise RuntimeError('No edge closes a consistent triplet (raise LOOP_MAX_DEG).')
    init = chooseInitialPair(kept, rows)
    images = sorted({k for e in kept for k in e})

    np.savetxt(OUT_DIR / 'edges.txt', sorted(kept), fmt='%d')
    np.savetxt(OUT_DIR / 'initPair.txt', np.array([init]), fmt='%d')

    errors = np.array([l[3] for l in loops])
    minLoop = {e: np.inf for e in edges}
    for a, b, c, err in loops:
        for e in ((a, b), (b, c), (a, c)):
            minLoop[e] = min(minLoop[e], err)
    saveTable([{'a': a, 'b': b, 'c': c, 'image_a': names[a], 'image_b': names[b],
                'image_c': names[c], 'loop_error_deg': round(err, 3),
                'consistent': err < cfg.LOOP_MAX_DEG} for a, b, c, err in loops],
              cfg.TABLES_DIR / 's04b_triplets.csv')
    saveTable([{'i': i, 'j': j, 'image_i': names[i], 'image_j': names[j],
                'inliers': int(rows[i, j]['inliers']),
                'median_parallax_deg': float(rows[i, j]['median_parallax_deg']),
                'consistent_triplets': nGood[i, j],
                'min_loop_error_deg': round(minLoop[i, j], 3) if np.isfinite(minLoop[i, j]) else '',
                'kept': (i, j) in kept} for i, j in edges],
              cfg.TABLES_DIR / 's04b_edges.csv')

    print(f'{len(loops)} triplets: median loop error {np.median(errors):.2f} deg, '
          f'{np.sum(errors < cfg.LOOP_MAX_DEG)} below {cfg.LOOP_MAX_DEG} deg')
    print(f'Kept {len(kept)} of {len(edges)} edges, {len(images)} images: '
          + ', '.join(names[k] for k in images))
    print(f'Initial pair: {names[init[0]]} - {names[init[1]]} '
          f'({rows[init]["inliers"]} inliers, parallax {rows[init]["median_parallax_deg"]} deg)')

    newIdx = np.flatnonzero(~ds['isOld']).tolist()
    pos = {k: n for n, k in enumerate(newIdx)}
    C = np.zeros((len(newIdx), len(newIdx)), int)
    for i, j in kept:
        C[pos[i], pos[j]] = C[pos[j], pos[i]] = int(rows[i, j]['inliers'])
    pu.plotLoopErrors(errors, cfg.LOOP_MAX_DEG, OUT_DIR / 'loopErrors.png')
    pu.plotMatchCounts(C, [names[k] for k in newIdx], OUT_DIR / 'keptEdges.png',
                       f'Kept edges (loop error < {cfg.LOOP_MAX_DEG} deg): E-RANSAC inliers')
    pu.finish(show)


def loadInliers():
    """Step 04 inliers of the kept edges only, in the same (filename) order."""
    kept = {tuple(e) for e in np.loadtxt(OUT_DIR / 'edges.txt', dtype=int, ndmin=2).tolist()}
    return {e: idx for e, idx in s04_essential_matrix.loadInliers().items() if e in kept}


def loadInitialPair():
    return tuple(np.loadtxt(OUT_DIR / 'initPair.txt', dtype=int).tolist())


if __name__ == '__main__':
    run(show=True)
