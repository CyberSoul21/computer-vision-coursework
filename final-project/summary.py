"""Write the main results of every step to summaries/summary_<oldImage>_<date>.txt (python summary.py)."""
import csv
import socket
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs
import s01_dataset
import s02_matching
import s03_unprojection
import s04_essential_matrix
import s04b_view_graph
import s10_incremental_sfm
import s11_localisation

SUMMARY_DIR = ROOT / 'summaries'
N_SEEDS = 3


def table(name):
    """Rows of a results/tables CSV as dicts, [] if the step was not run."""
    path = cfg.TABLES_DIR / name
    if not path.exists():
        return []
    with path.open() as file:
        return list(csv.DictReader(file))


def shuffledBaseline(ds, old):
    """s11 PnP inliers with the real 2D-3D candidates and with shuffled ones (chance level)."""
    scene = s10_incremental_sfm.load()
    data = s02_matching.load()
    idx, cols = s11_localisation.correspondences(old, scene, data['matches'])
    X = scene['X_w'][:, cols]
    x = data['xData'][old][:, idx]
    v = s03_unprojection.load()['v'][old][:, idx]
    rng = np.random.default_rng(cfg.SEED)
    real, shuffled = [], []
    for seed in range(N_SEEDS):
        for Xs, out in ((X, real), (X[:, rng.permutation(X.shape[1])], shuffled)):
            result = fs.estimatePose(Xs, x, v, ds['K'], ds['D'], cfg.PNP_THRESHOLD_PX,
                                     cfg.PNP_MAX_ATTEMPTS, seed)
            out.append(0 if result is None else int(result[1].sum()))
    return real, shuffled


def run(outDir=SUMMARY_DIR):
    ds = s01_dataset.load(withImages=False)
    old, = np.flatnonzero(ds['isOld'])
    oldName = ds['names'][old]
    now = datetime.now()
    L = []

    # ---------------------------------------------------------------- header
    L.append(f'=== SUMMARY  {oldName}   {now:%Y-%m-%d %H:%M}   host: {socket.gethostname()}')
    L.append(f'SP {cfg.SP_MAX_KEYPOINTS} kp, LG filter {cfg.LG_FILTER_THRESHOLD} | '
             f'ESS {cfg.ESS_THRESHOLD_PX} px, min {cfg.MIN_PAIR_INLIERS} inliers | '
             f'LOOP {cfg.LOOP_MAX_DEG} deg, init parallax {cfg.LOOP_INIT_MIN_PARALLAX_DEG} deg')
    L.append(f'TRI {cfg.TRI_MAX_RESIDUAL_PX} px, {cfg.MIN_TRI_ANGLE_DEG} deg | '
             f'PnP {cfg.PNP_THRESHOLD_PX} px, min {cfg.PNP_MIN_INLIERS} inliers, '
             f'{cfg.PNP_MAX_ATTEMPTS} attempts | seed {cfg.SEED}')

    # ---------------------------------------------------------------- s02
    kp = {r['image']: int(r['keypoints']) for r in table('s02_keypoints.csv')}
    rows = table('s02_matches.csv')
    oldRows = [r for r in rows if int(r['i']) == old]
    newNew = [int(r['matches']) for r in rows if int(r['i']) != old]
    if oldRows:
        counts = [int(r['matches']) for r in oldRows]
        top = sorted(oldRows, key=lambda r: -int(r['matches']))[:5]
        L.append(f'--- s02  old keypoints {kp.get(oldName)} | old-new matches {sum(counts)} '
                 f'(mean {np.mean(counts):.0f}/img) | new-new median {np.median(newNew):.0f}')
        L.append('         top: ' + ', '.join(f"{r['image_j']} ({r['matches']}, score {r['mean_score']})"
                                          for r in top))

    # ---------------------------------------------------------------- s03
    for r in table('s03_unprojection.csv'):
        if r['image'] == oldName:
            L.append(f"--- s03  old theta max {r['theta_max_deg']} deg, "
                     f"{r['pct_over_70deg']} % keypoints beyond 70 deg")

    # ---------------------------------------------------------------- s04
    rows = table('s04_essential.csv')
    if rows:
        edges = [r for r in rows if r['graph_edge'] == 'True']
        L.append(f'--- s04  {len(rows)} pairs, {len(edges)} graph edges, median inliers '
                 f"{np.median([float(r['inlier_%']) for r in edges]):.1f} % (edges) | "
                 f's04 initial pair {s04_essential_matrix.loadInitialPair()} (replaced by s04b)')

    # ---------------------------------------------------------------- s04b
    triplets, rows = table('s04b_triplets.csv'), table('s04b_edges.csv')
    if rows:
        kept = [r for r in rows if r['kept'] == 'True']
        images = sorted({int(r[c]) for r in kept for c in ('i', 'j')})
        i0, j0 = s04b_view_graph.loadInitialPair()
        pair = [r for r in kept if {int(r['i']), int(r['j'])} == {i0, j0}][0]
        L.append(f'--- s04b {len(triplets)} triplets, median loop error '
                 f"{np.median([float(r['loop_error_deg']) for r in triplets]):.2f} deg, "
                 f"{sum(r['consistent'] == 'True' for r in triplets)} consistent | "
                 f'kept {len(kept)}/{len(rows)} edges, {len(images)} images {images}')
        L.append(f"         initial pair {i0}-{j0}: {pair['inliers']} inliers, "
                 f"parallax {pair['median_parallax_deg']} deg")

    # ---------------------------------------------------------------- s05
    lengths, perImage = table('s05_track_lengths.csv'), table('s05_tracks_per_image.csv')
    if lengths:
        L.append(f"--- s05  {sum(int(r['tracks']) for r in lengths)} tracks, max length "
                 f"{max(int(r['length']) for r in lengths)}, "
                 f"{sum(int(r['track_observations']) > 0 for r in perImage)} images with observations")

    # ---------------------------------------------------------------- s06-s09
    for r in table('s06_relative_pose.csv'):
        L.append(f"--- s06  {r['image_world']}-{r['image_2']}: {r['in_front']}/{r['inliers']} in front, "
                 f"rotation {r['rotation_deg']} deg, median tri angle {r['median_tri_angle_deg']} deg")
    for r in table('s07_triangulation.csv'):
        L.append(f"--- s07  {r['map_points']}/{r['candidate_tracks']} points, "
                 f"RMSE {r['reprojection_rmse_px']} px")
    for r in table('s08_bundle_adjustment.csv'):
        L.append(f"--- s08  {r['points']} points, RMSE {r['rmse_before_px']} -> {r['rmse_after_px']} px")
    for r in table('s09_pose_estimation.csv'):
        L.append(f"--- s09  {r['image']}: {r['inliers']}/{r['correspondences']} inliers, "
                 f"RMSE {r['rmse_before_px']} -> {r['rmse_after_px']} px")

    # ---------------------------------------------------------------- s10
    final, attempts = table('s10_final_ba.csv'), table('s10_registration.csv')
    if final:
        r = final[0]
        cams = np.loadtxt(s10_incremental_sfm.OUT_DIR / 'registeredCameras.txt', dtype=int, ndmin=1)
        L.append(f"--- s10  {r['cameras']} cameras {sorted(cams.tolist())}, {r['points']} points, "
                 f"{r['observations']} obs, RMSE {r['rmse_after_px']} px "
                 f"(median {r['median_after_px']}, max {r['max_after_px']})")
        last = max(int(a['cameras_before']) for a in attempts)
        failed = [a for a in attempts if int(a['cameras_before']) == last and a['status'] != 'registered']
        L.append('         not registered: ' + ', '.join(f"{a['image']} ({a['inliers']}/{a['matches']})"
                                                     for a in failed))

    # ---------------------------------------------------------------- s11
    for r in table('s11_localisation.csv'):
        real, shuffled = shuffledBaseline(ds, old)
        L.append(f"--- s11  candidates {r['candidates']} -> inliers {r['inliers']} / min {r['minimum']} "
                 f"at {r['threshold_px']} px -> {r['status'].upper()}")
        L.append(f'         inliers real {real} vs shuffled {shuffled} (seeds 0-{N_SEEDS - 1})')
        if r['status'] == 'accepted':
            T = s11_localisation.load()['T_w_c']
            L.append(f"         pose: rotation {cvl.rotationError(np.eye(3), T[:3, :3]):.2f} deg vs world, "
                     f'centre {np.round(T[:3, 3], 3)} baselines, RMSE {r["inlier_rmse_px"]} px')

    # ---------------------------------------------------------------- times
    times = table('main_times.csv')
    if times:
        L.append('--- times (last main.py run only): ' +
                 ', '.join(f"{r['step'].split('_')[0]} {r['time_s']}" for r in times) +
                 f" | total {sum(float(r['time_s']) for r in times):.1f} s")

    outDir.mkdir(exist_ok=True)
    path = outDir / f'summary_{oldName}_{now:%Y%m%d_%H%M}.txt'
    path.write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(f'\nSaved {path}')


if __name__ == '__main__':
    run()
