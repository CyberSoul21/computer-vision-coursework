"""Connect verified observations into tracks, with -1 for missing views."""
import collections

import numpy as np

import config as cfg
import fisheyeSfM as fs
import plotUtils as pu
import s01_dataset
import s02_matching
import s04_essential_matrix
from tableUtils import saveTable

OUT_DIR = cfg.stepDir('s05_feature_tracks')


def run(show=False):
    ds = s01_dataset.load(withImages=False)
    names, isOld = ds['names'], ds['isOld']
    xData = s02_matching.loadKeypoints()
    pairInliers = s04_essential_matrix.loadInliers()
    i0, j0 = s04_essential_matrix.loadInitialPair()
    nImages = len(names)
    newIdx = np.flatnonzero(~isOld).tolist()

    # ---- tracks
    tracks, nConf, nObsConf = fs.buildTracks(pairInliers, nImages)
    lengths = (tracks >= 0).sum(axis=1)
    keep = lengths >= cfg.MIN_TRACK_LENGTH
    tracks, lengths = tracks[keep], lengths[keep]
    if len(tracks) == 0:
        raise ValueError('No consistent tracks survived step 05.')
    np.savetxt(OUT_DIR / 'tracks.txt', tracks, fmt='%d')

    obs = (tracks >= 0).sum(axis=0)
    nKeypoints = [x.shape[1] for x in xData]
    count = collections.Counter(lengths.tolist())
    saveTable([{'length': l, 'tracks': count[l]} for l in sorted(count)],
              cfg.TABLES_DIR / 's05_track_lengths.csv')
    saveTable([{'image': names[k], 'keypoints': nKeypoints[k], 'track_observations': int(obs[k]),
                'in_track_%': round(100 * obs[k] / max(nKeypoints[k], 1), 1)} for k in newIdx],
              cfg.TABLES_DIR / 's05_tracks_per_image.csv')

    both = (tracks[:, i0] >= 0) & (tracks[:, j0] >= 0)
    print(f'{len(tracks)} tracks, {nConf} conflicts ({nObsConf} observations)')
    print(f'{both.sum()} shared tracks, {(both & (lengths >= 3)).sum()} seen in another view')

    pu.plotTrackLengths(lengths, OUT_DIR / 'trackLengths.png')
    pu.plotObsPerImage(obs, nKeypoints, newIdx, names, OUT_DIR / 'obsPerImage.png')
    images = {k: s01_dataset.loadImage(ds['paths'][k]) for k in np.flatnonzero(tracks[0] >= 0)}
    pu.plotTrackExample(tracks[0], xData, images, names, cfg.TRACK_PATCH_HALF,
                     OUT_DIR / 'trackExample.png')
    pu.finish(show)


def load():
    return np.loadtxt(OUT_DIR / 'tracks.txt', dtype=int, ndmin=2)


if __name__ == '__main__':
    run(show=True)
