"""
s04_essential_matrix.py - Step 4: two-view geometry of every pair (rays).

For every new-new pair (12 new images -> 66 pairs): essential matrix from the
matched rays with RANSAC (Lab 3 ransac + eight-point on rays + angular residual).
    - inliers of each pair  -> verified match graph (step 5 builds tracks from it)
    - E of each pair        -> step 6 decomposes the one of the initial pair
    - initial pair          -> most inliers among pairs with enough inliers AND parallax
The old image is NOT used to build the map. The old-new pairs are only evaluated
as a diagnostic, against the chance level (same RANSAC on shuffled matches).

Output: results/s04_essential_matrix/
    E/E_<i>_<j>.txt              (3x3) essential matrix E_ji of every new-new pair
    inliers/inliers_<i>_<j>.txt  inlier matches (idx_i idx_j), pairs with >= MIN_PAIR_INLIERS
    old/E_<i>_<j>.txt, old/inliers_<i>_<j>.txt   old-new diagnostic (NOT used by the map)
    initPair.txt                 i j of the initial pair
    inlierCounts.png             inliers per new-new pair
    initPair_matches.png         initial pair: inliers (green) and outliers (red)
    initPair_epipolar.png        initial pair: epipolar curves of some inliers
    oldDiagnostic.png            old-new inliers vs chance level
    results/tables/s04_essential.csv, s04_old_diagnostic.csv
"""
import io
import csv
import time
import itertools
import contextlib
import numpy as np
import matplotlib.pyplot as plt

import config as cfg
import fisheyeSfM as fs
import s01_dataset
import s02_matching
import s03_unprojection

OUT_DIR = cfg.stepDir('s04_essential_matrix')
E_DIR = OUT_DIR / 'E'
INL_DIR = OUT_DIR / 'inliers'
OLD_DIR = OUT_DIR / 'old'


# ======================================================================
# Per pair
# ======================================================================
def pairRays(v, matches, i, j):
    """Matched rays of pair (i, j): columns of v_i and v_j given by the match indices."""
    idx = matches[(i, j)]['idx']
    return v[i][:, idx[:, 0]], v[j][:, idx[:, 1]]


def estimatePair(v1, v2, thr, seed):
    """
    E + RANSAC of one pair, plus the numbers for the table.
     -output: dict with E, inliers (mask over the matches), nMatches, nInliers,
              residual (median angular residual of the inliers, deg),
              parallax (median parallax of the inliers, deg), time (s).
    """
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):       # silence the per-call ransac print
        E, inl = fs.ransacEssentialRays(v1, v2, thr, P=cfg.ESS_RANSAC_P,
                                        maxAttempts=cfg.ESS_MAX_ATTEMPTS, seed=seed)
    dt = time.perf_counter() - t0
    n = int(inl.sum())
    return {'E': E, 'inliers': inl, 'nMatches': v1.shape[1], 'nInliers': n,
            'residual': float(np.degrees(np.median(fs.essentialResidualsRays(E, v1[:, inl], v2[:, inl]))))
                        if n else np.nan,
            'parallax': float(np.median(fs.parallaxAngles(v1[:, inl], v2[:, inl]))) if n >= 3 else np.nan,
            'time': dt}


def chanceLevel(v1, v2, thr, nShuffles, seed):
    """
    Inliers found by the same RANSAC when the matches are shuffled (random
    correspondences). Real matches must give clearly more than this.
     -output: (mean, max) number of inliers over nShuffles runs.
    """
    if v1.shape[1] < 8:
        return 0.0, 0
    rng = np.random.default_rng(seed)
    counts = []
    for s in range(nShuffles):
        perm = rng.permutation(v2.shape[1])
        with contextlib.redirect_stdout(io.StringIO()):
            _, inl = fs.ransacEssentialRays(v1, v2[:, perm], thr, P=cfg.ESS_RANSAC_P,
                                            maxAttempts=cfg.ESS_MAX_ATTEMPTS, seed=seed + s)
        counts.append(int(inl.sum()))
    return float(np.mean(counts)), int(np.max(counts))


def chooseInitialPair(results):
    """Most inliers among the pairs with >= INIT_MIN_INLIERS and parallax >= INIT_MIN_PARALLAX_DEG."""
    cands = [p for p, r in results.items()
             if r['nInliers'] >= cfg.INIT_MIN_INLIERS and r['parallax'] >= cfg.INIT_MIN_PARALLAX_DEG]
    if not cands:
        raise RuntimeError('No pair satisfies INIT_MIN_INLIERS and INIT_MIN_PARALLAX_DEG '
                           '(see the table and relax them in config.py)')
    return max(cands, key=lambda p: results[p]['nInliers'])


# ======================================================================
# Figures
# ======================================================================
def plotInlierCounts(results, idx, names, fileName):
    n = len(idx)
    C = np.zeros((n, n), int)
    for a, b in itertools.combinations(range(n), 2):
        C[a, b] = C[b, a] = results[(idx[a], idx[b])]['nInliers']
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(C, cmap='viridis')
    for a in range(n):
        for b in range(n):
            if a != b:
                ax.text(b, a, C[a, b], ha='center', va='center', fontsize=7,
                        color='w' if C[a, b] < C.max() / 2 else 'k')
    labels = [names[k] for k in idx]
    ax.set_xticks(range(n), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_title(f'E-RANSAC inliers per pair ({cfg.ESS_THRESHOLD_PX} px)')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotInlierMatches(img1, img2, x1, x2, inl, title, fileName, maxLines=300, seed=0):
    """Side by side: inliers green, outliers red (random subset of each)."""
    W = img1.shape[1]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.imshow(np.hstack((img1, img2)))
    for mask, colour, lw in [(~inl, 'r', 0.4), (inl, 'lime', 0.7)]:
        k = np.flatnonzero(mask)
        if k.size > maxLines:
            k = rng.choice(k, maxLines, replace=False)
        for q in k:
            ax.plot([x1[0, q], x2[0, q] + W], [x1[1, q], x2[1, q]], '-', color=colour, lw=lw)
    ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotEpipolarCurves(img1, img2, x1, x2, v1, E, K, D, nCurves, title, fileName, seed=0):
    """Points in image 1 and their epipolar curves in image 2 (same colour); the match must lie on its curve."""
    rng = np.random.default_rng(seed)
    sel = rng.choice(x1.shape[1], size=min(nCurves, x1.shape[1]), replace=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1.imshow(img1); ax2.imshow(img2)
    for c, q in enumerate(sel):
        col = plt.cm.tab10(c % 10)
        ax1.plot(x1[0, q], x1[1, q], 'o', color=col, markersize=6, mec='k')
        curve = fs.epipolarCurve(E, v1[:, q], K, D)
        ax2.plot(curve[0], curve[1], '-', color=col, lw=1)
        ax2.plot(x2[0, q], x2[1, q], 'o', color=col, markersize=6, mec='k')
    for ax in (ax1, ax2):
        ax.set_xlim(0, img1.shape[1]); ax.set_ylim(img1.shape[0], 0); ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotOldDiagnostic(diag, names, fileName):
    """Old-new: real inliers vs chance level (mean and max of the shuffled runs)."""
    pairs = sorted(diag)
    lab = [names[j] for _, j in pairs]
    real = [diag[p]['nInliers'] for p in pairs]
    cMean = [diag[p]['chanceMean'] for p in pairs]
    cMax = [diag[p]['chanceMax'] for p in pairs]
    x = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, real, 0.4, label='real matches')
    ax.bar(x + 0.2, cMean, 0.4, label='shuffled (mean)', color='grey')
    ax.plot(x + 0.2, cMax, 'k_', markersize=14, label='shuffled (max)')
    ax.set_xticks(x, lab, rotation=45, fontsize=8)
    ax.set_ylabel('E-RANSAC inliers')
    ax.set_title(f'{names[pairs[0][0]]} vs new images: inliers vs chance level')
    ax.legend()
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
    K, D, names, images, isOld = ds['K'], ds['D'], ds['names'], ds['images'], ds['isOld']
    mt = s02_matching.load()
    xData, matches = mt['xData'], mt['matches']
    v = s03_unprojection.load()['v']

    thr = cfg.ESS_THRESHOLD_PX / K[0, 0]                     # pixels -> radians
    newIdx = [int(k) for k in np.flatnonzero(~isOld)]
    oldIdx = [int(k) for k in np.flatnonzero(isOld)]
    print(f'Threshold: {cfg.ESS_THRESHOLD_PX} px -> {np.degrees(thr):.3f} deg')

    # ---- new-new pairs: the map
    t0 = time.perf_counter()
    results = {}
    for i, j in itertools.combinations(newIdx, 2):
        results[(i, j)] = estimatePair(*pairRays(v, matches, i, j), thr, cfg.SEED)
    tNew = time.perf_counter() - t0
    init = chooseInitialPair(results)

    # ---- old-new pairs: diagnostic only
    diag = {}
    for o in oldIdx:
        for j in newIdx:
            v1, v2 = pairRays(v, matches, o, j)
            diag[(o, j)] = estimatePair(v1, v2, thr, cfg.SEED)
            diag[(o, j)]['chanceMean'], diag[(o, j)]['chanceMax'] = \
                chanceLevel(v1, v2, thr, cfg.N_SHUFFLES, cfg.SEED)

    # ---- save (txt like the labs)
    for d in (E_DIR, INL_DIR, OLD_DIR):
        d.mkdir(exist_ok=True)
    for (i, j), r in results.items():
        if r['E'] is not None:
            np.savetxt(E_DIR / f'E_{i}_{j}.txt', r['E'])
        if r['nInliers'] >= cfg.MIN_PAIR_INLIERS:
            np.savetxt(INL_DIR / f'inliers_{i}_{j}.txt',
                       matches[(i, j)]['idx'][r['inliers']], fmt='%d')
    for (o, j), r in diag.items():
        if r['E'] is not None:
            np.savetxt(OLD_DIR / f'E_{o}_{j}.txt', r['E'])
            np.savetxt(OLD_DIR / f'inliers_{o}_{j}.txt',
                       matches[(o, j)]['idx'][r['inliers']], fmt='%d')
    np.savetxt(OUT_DIR / 'initPair.txt', np.array([init]), fmt='%d')

    # ---- tables
    saveTable([{'i': i, 'j': j, 'image_i': names[i], 'image_j': names[j],
                'matches': r['nMatches'], 'inliers': r['nInliers'],
                'inlier_%': round(100 * r['nInliers'] / max(r['nMatches'], 1), 1),
                'median_residual_deg': round(r['residual'], 4),
                'median_parallax_deg': round(r['parallax'], 2),
                'graph_edge': r['nInliers'] >= cfg.MIN_PAIR_INLIERS,
                'time_s': round(r['time'], 3)}
               for (i, j), r in results.items()],
              cfg.TABLES_DIR / 's04_essential.csv')
    saveTable([{'image_old': names[o], 'image_new': names[j],
                'matches': r['nMatches'], 'inliers': r['nInliers'],
                'chance_mean': r['chanceMean'], 'chance_max': r['chanceMax'],
                'above_chance': r['nInliers'] > r['chanceMax']}
               for (o, j), r in diag.items()],
              cfg.TABLES_DIR / 's04_old_diagnostic.csv')

    # ---- summary
    edges = sum(r['nInliers'] >= cfg.MIN_PAIR_INLIERS for r in results.values())
    print(f'New-new pairs: {len(results)}, graph edges (>= {cfg.MIN_PAIR_INLIERS} inliers): {edges}')
    print('Initial pair candidates (inliers, parallax):')
    ranked = sorted(results, key=lambda p: -results[p]['nInliers'])[:5]
    for p in ranked:
        r = results[p]
        mark = '  <- chosen' if p == init else ''
        print(f'  {names[p[0]]:>10} - {names[p[1]]:<10} {r["nInliers"]:5d} inliers '
              f'({100*r["nInliers"]/r["nMatches"]:4.1f} %), parallax {r["parallax"]:5.2f} deg{mark}')
    print(f'Initial pair: {names[init[0]]} - {names[init[1]]}')
    print('Old-new diagnostic (inliers | chance mean / max):')
    for (o, j), r in diag.items():
        flag = 'above chance' if r['nInliers'] > r['chanceMax'] else ''
        print(f'  {names[o]} - {names[j]:<10} {r["nInliers"]:4d} | '
              f'{r["chanceMean"]:5.1f} / {r["chanceMax"]:3d}  {flag}')
    print(f'Step 4 (new-new) done in {tNew:.1f} s ({tNew/len(results):.2f} s/pair)')

    # ---- figures
    plotInlierCounts(results, newIdx, names, OUT_DIR / 'inlierCounts.png')
    i, j = init
    idx = matches[(i, j)]['idx']
    x1, x2 = xData[i][:, idx[:, 0]], xData[j][:, idx[:, 1]]
    r = results[init]
    plotInlierMatches(images[i], images[j], x1, x2, r['inliers'],
                      f'{names[i]} - {names[j]}: {r["nInliers"]}/{r["nMatches"]} inliers',
                      OUT_DIR / 'initPair_matches.png', seed=cfg.SEED)
    inl = r['inliers']
    plotEpipolarCurves(images[i], images[j], x1[:, inl], x2[:, inl],
                       v[i][:, idx[inl, 0]], r['E'], K, D, cfg.N_EPIPOLAR_CURVES,
                       f'Epipolar curves {names[i]} -> {names[j]} (inliers)',
                       OUT_DIR / 'initPair_epipolar.png', seed=cfg.SEED)
    plotOldDiagnostic(diag, names, OUT_DIR / 'oldDiagnostic.png')
    if show:
        plt.show()
    plt.close('all')


def load():
    """
    Read the step 4 output (new-new pairs only; the old diagnostic is not loaded).
     -output: dict with
         initPair: (i, j)
         E:        dict (i, j) -> (3x3) E_ji, every new-new pair with an estimate
         inliers:  dict (i, j) -> (Kx2) inlier keypoint indices [idx_i, idx_j],
                   only graph edges (>= MIN_PAIR_INLIERS)
    """
    def key(f):
        return tuple(int(s) for s in f.stem.split('_')[1:])
    return {'initPair': tuple(int(k) for k in np.loadtxt(OUT_DIR / 'initPair.txt', dtype=int)),
            'E': {key(f): np.loadtxt(f) for f in sorted(E_DIR.glob('E_*_*.txt'))},
            'inliers': {key(f): np.loadtxt(f, dtype=int, ndmin=2).reshape(-1, 2)
                        for f in sorted(INL_DIR.glob('inliers_*_*.txt'))}}


if __name__ == '__main__':
    run(show=True)
