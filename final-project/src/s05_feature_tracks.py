"""
s05_feature_tracks.py - Step 5: feature tracks from the verified matches.

Step 4 gives pairwise inliers (keypoint a of image i <-> keypoint b of image j).
One physical point of the colon is usually seen in MORE than two images: the
pairwise matches are chained into tracks (connected components, union-find).
One track = one future 3D point, with one observation per image where it is seen:
    - triangulation and bundle adjustment (steps 7, 8, 10) work per track
    - PnP (steps 9-11): a keypoint in a triangulated track gives a 2D-3D match
Only the new-new inliers of step 4 are used (the old image is NOT part of the map).
Inconsistent tracks (two keypoints of the same image) are dropped entirely.

Output: results/s05_feature_tracks/
    tracks.txt          (nTracks x nImages) keypoint index of each track in each
                        image, -1 if not seen (column = image index, 0 = old)
    trackLengths.png    histogram of the track lengths
    obsPerImage.png     track observations per image
    trackExample.png    the longest track: patch around its keypoint in every image
    results/tables/s05_track_lengths.csv, s05_tracks_per_image.csv
"""
import csv
import collections
import numpy as np
import matplotlib.pyplot as plt

import config as cfg
import fisheyeSfM as fs
import s01_dataset
import s02_matching
import s04_essential_matrix

OUT_DIR = cfg.stepDir('s05_feature_tracks')


# ======================================================================
# Figures
# ======================================================================
def plotTrackLengths(lengths, fileName):
    count = collections.Counter(lengths.tolist())
    L = np.arange(cfg.MIN_TRACK_LENGTH, lengths.max() + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(L, [count[l] for l in L])
    ax.set_yscale('log')
    ax.set_xticks(L)
    ax.set_xlabel('track length (number of images)')
    ax.set_ylabel('number of tracks (log)')
    ax.set_title(f'{len(lengths)} tracks, mean length {lengths.mean():.2f}')
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotObsPerImage(obs, nKeypoints, idx, names, fileName):
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(idx))
    ax.bar(x, [nKeypoints[k] for k in idx], color='lightgrey', label='keypoints')
    ax.bar(x, [obs[k] for k in idx], label='keypoints in a track')
    ax.set_xticks(x, [names[k] for k in idx], rotation=90, fontsize=8)
    ax.set_ylabel('count')
    ax.set_title('Track observations per image')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def plotTrackExample(track, xData, images, names, half, fileName):
    """Patch around the keypoint of one track in every image where it is seen: all must show the same spot."""
    views = np.flatnonzero(track >= 0)
    fig, axs = plt.subplots(1, len(views), figsize=(2.2 * len(views), 2.6), squeeze=False)
    for ax, k in zip(axs[0], views):
        u, w = np.round(xData[k][:2, track[k]]).astype(int)
        img = np.pad(images[k], ((half, half), (half, half), (0, 0)))   # keypoints near the border
        ax.imshow(img[w:w + 2 * half + 1, u:u + 2 * half + 1])
        ax.plot(half, half, '+', color='lime', markersize=12, mew=1.5)
        ax.set_title(names[k], fontsize=8)
        ax.axis('off')
    fig.suptitle(f'Longest track ({len(views)} images)')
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
    names, images, isOld = ds['names'], ds['images'], ds['isOld']
    xData = s02_matching.load()['xData']
    s04 = s04_essential_matrix.load()
    pairInliers, (i0, j0) = s04['inliers'], s04['initPair']
    nImages = len(names)
    newIdx = [int(k) for k in np.flatnonzero(~isOld)]

    # ---- tracks
    tracks, nConf, nObsConf = fs.buildTracks(pairInliers, nImages)
    lengths = (tracks >= 0).sum(axis=1)
    keep = lengths >= cfg.MIN_TRACK_LENGTH
    tracks, lengths = tracks[keep], lengths[keep]
    nComp = len(keep) + nConf

    # ---- save (txt like the labs)
    np.savetxt(OUT_DIR / 'tracks.txt', tracks, fmt='%d')

    # ---- tables
    obs = (tracks >= 0).sum(axis=0)
    nKeypoints = [x.shape[1] for x in xData]
    count = collections.Counter(lengths.tolist())
    saveTable([{'length': l, 'tracks': count[l]} for l in sorted(count)],
              cfg.TABLES_DIR / 's05_track_lengths.csv')
    saveTable([{'image': names[k], 'keypoints': nKeypoints[k], 'track_observations': int(obs[k]),
                'in_track_%': round(100 * obs[k] / max(nKeypoints[k], 1), 1)} for k in newIdx],
              cfg.TABLES_DIR / 's05_tracks_per_image.csv')

    # ---- summary
    nMatches = sum(len(m) for m in pairInliers.values())
    both = (tracks[:, i0] >= 0) & (tracks[:, j0] >= 0)
    print(f'Verified matches (step 4 inliers, {len(pairInliers)} pairs): {nMatches}')
    print(f'Connected components: {nComp}, inconsistent (dropped): {nConf} '
          f'({100 * nConf / max(nComp, 1):.1f} %), observations lost: {nObsConf}')
    print(f'Tracks kept (length >= {cfg.MIN_TRACK_LENGTH}): {len(tracks)}, '
          f'mean length {lengths.mean():.2f}, max {lengths.max()}')
    print('Tracks per length: ' + ', '.join(f'{l}: {count[l]}' for l in sorted(count)))
    print(f'Initial pair {names[i0]} - {names[j0]}: {both.sum()} shared tracks, '
          f'{(both & (lengths >= 3)).sum()} also seen in a third image')
    print('Observations per image:')
    for k in newIdx:
        print(f'  {names[k]:<10} {obs[k]:5d} / {nKeypoints[k]:5d} keypoints')

    # ---- figures
    plotTrackLengths(lengths, OUT_DIR / 'trackLengths.png')
    plotObsPerImage(obs, nKeypoints, newIdx, names, OUT_DIR / 'obsPerImage.png')
    plotTrackExample(tracks[0], xData, images, names, cfg.TRACK_PATCH_HALF,
                     OUT_DIR / 'trackExample.png')
    if show:
        plt.show()
    plt.close('all')


def load():
    """
    Read the step 5 output.
     -output:
         tracks: (nTracks x nImages) int, keypoint index of each track in each image
                 (-1 = not seen). Observations of image k: tracks[:, k] >= 0.
    """
    return np.loadtxt(OUT_DIR / 'tracks.txt', dtype=int, ndmin=2)


if __name__ == '__main__':
    run(show=True)
