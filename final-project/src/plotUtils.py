#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 3
#
# Title: Bundle Adjustment and Multiview Geometry
#
# Date: 26 October 2020
#
#####################################################################################
#
# Authors: Jesus Bermudez, Richard Elvira, Jose Lamarca, JMM Montiel
#
# Version: 1.0
#
#####################################################################################

import collections
import itertools

import matplotlib.pyplot as plt
from matplotlib import cm, colors
import numpy as np

import config as cfg
import cvLibrary as cvl
import fisheyeSfM as fs


def saveFigure(fig, fileName):
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


def finish(show):
    if show:
        plt.show()
    plt.close('all')


def plotResidual(x,xProjected,strStyle):
    """
        Plot the residual between an image point and an estimation based on a projection model.
         -input:
             x: Image points.
             xProjected: Projected points.
             strStyle: Line style.
         -output: None
         """

    for k in range(x.shape[1]):
        plt.plot([x[0, k], xProjected[0, k]], [x[1, k], xProjected[1, k]], strStyle)

def plotNumberedImagePoints(x,strColor,offset):
    """
        Plot indexes of points on a 2D image.
         -input:
             x: Points coordinates.
             strColor: Color of the text.
             offset: Offset from the point to the text.
         -output: None
         """
    for k in range(x.shape[1]):
        plt.text(x[0, k]+offset, x[1, k]+offset, str(k), color=strColor)

def plotNumbered3DPoints(ax, X,strColor, offset):
    """
        Plot indexes of points on a 3D plot.
         -input:
             ax: axis handle
             X: Points coordinates.
             strColor: Color of the text.
             offset: Offset from the point to the text.
         -output: None
         """
    for k in range(X.shape[1]):
        ax.text(X[0, k]+offset, X[1, k]+offset, X[2,k]+offset, str(k), color=strColor)

def draw3DLine(ax, xIni, xEnd, strStyle, lColor, lWidth):
    """
    Draw a segment in a 3D plot
    -input:
        ax: axis handle
        xIni: Initial 3D point.
        xEnd: Final 3D point.
        strStyle: Line style.
        lColor: Line color.
        lWidth: Line width.
    """
    ax.plot([np.squeeze(xIni[0]), np.squeeze(xEnd[0])], [np.squeeze(xIni[1]), np.squeeze(xEnd[1])], [np.squeeze(xIni[2]), np.squeeze(xEnd[2])],
            strStyle, color=lColor, linewidth=lWidth)

def drawRefSystem(ax, T_w_c, strStyle, nameStr):
    """
        Draw a reference system in a 3D plot: Red for X axis, Green for Y axis, and Blue for Z axis
    -input:
        ax: axis handle
        T_w_c: (4x4 matrix) Reference system C seen from W.
        strStyle: lines style.
        nameStr: Name of the reference system.
    """
    draw3DLine(ax, T_w_c[0:3, 3:4], T_w_c[0:3, 3:4] + T_w_c[0:3, 0:1], strStyle, 'r', 1)
    draw3DLine(ax, T_w_c[0:3, 3:4], T_w_c[0:3, 3:4] + T_w_c[0:3, 1:2], strStyle, 'g', 1)
    draw3DLine(ax, T_w_c[0:3, 3:4], T_w_c[0:3, 3:4] + T_w_c[0:3, 2:3], strStyle, 'b', 1)
    ax.text(np.squeeze( T_w_c[0, 3]+0.1), np.squeeze( T_w_c[1, 3]+0.1), np.squeeze( T_w_c[2, 3]+0.1), nameStr)


# s01_dataset

def plotDataset(images, names, isOld, fileName):
    """Grid with all images, old image first (red title)."""
    nCols = 5
    nRows = int(np.ceil(len(images) / nCols))
    fig, axs = plt.subplots(nRows, nCols, figsize=(3.2*nCols, 2.6*nRows))
    for ax in axs.ravel():
        ax.axis('off')
    for ax, img, name, old in zip(axs.ravel(), images, names, isOld):
        ax.imshow(img)
        ax.set_title(f'{name} ({"old" if old else "new"})', fontsize=9,
                     color='r' if old else 'k')
    fig.suptitle('Dataset: old image (Seq_027) and new images (Seq_035)')
    return saveFigure(fig, fileName)


# s02_matching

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
    return saveFigure(fig, fileName)


def plotMatchCounts(C, names, fileName, title="LightGlue matches per pair (row/column 0 = old image)"):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(C, cmap='viridis')
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, C[i, j], ha='center', va='center', fontsize=7,
                        color='w' if C[i, j] < C.max() / 2 else 'k')
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    return saveFigure(fig, fileName)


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
    return saveFigure(fig, fileName)


# s03_unprojection

def plotRayAngles(thetaAll, img, x, theta, title, fileName):
    """Left: histogram of theta over all keypoints. Right: keypoints coloured by theta."""
    tMax = max(t.max() for t in thetaAll)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(np.concatenate(thetaAll), bins=45, range=(0, 90), color='steelblue')
    for ang, ls in [(cfg.PINHOLE_REF_DEG, '--'), (60, ':'), (70, ':')]:
        ax1.axvline(ang, color='k', ls=ls, lw=1)
        ax1.text(ang + 0.5, ax1.get_ylim()[1] * 0.95, f'{ang}°', fontsize=8)
    ax1.set_xlabel('theta: angle between ray and optical axis (deg)')
    ax1.set_ylabel('keypoints (all images)')
    ax1.set_title('Ray angles of all keypoints')

    ax2.imshow(img)
    sc = ax2.scatter(x[0], x[1], c=theta, cmap='jet', vmin=0, vmax=tMax, s=3)
    fig.colorbar(sc, ax=ax2, label='theta (deg)')
    ax2.set_title(title)
    ax2.axis('off')

    return saveFigure(fig, fileName)


def plotRays3D(img, x, v, theta, title, fileName, nRays, seed):
    """
    Left: image with a subset of keypoints coloured by theta.
    Right: the same keypoints as rays from the camera centre (camera frame),
    same colours, with a reference cone of a pinhole camera (PINHOLE_REF_DEG).
    """
    rng = np.random.default_rng(seed)
    sel = rng.choice(v.shape[1], size=min(nRays, v.shape[1]), replace=False)
    norm = colors.Normalize(0, theta.max())
    col = cm.jet(norm(theta[sel]))

    fig = plt.figure(figsize=(15, 6))

    # ---- image
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img)
    ax1.scatter(x[0, sel], x[1, sel], c=col, s=8)
    ax1.set_title(f'{title}: {len(sel)} keypoints')
    ax1.axis('off')

    # ---- rays in 3D (camera frame: x right, y down, z forward)
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    drawRefSystem(ax2, np.eye(4), '-', 'C')
    for k, c in zip(sel, col):
        ax2.plot([0, v[0, k]], [0, v[1, k]], [0, v[2, k]], color=c, lw=0.5)
    ax2.scatter(v[0, sel], v[1, sel], v[2, sel], c=col, s=6)

    # reference cone of a pinhole camera
    a = np.radians(cfg.PINHOLE_REF_DEG)
    phi = np.linspace(0, 2*np.pi, 60)
    ax2.plot(np.sin(a)*np.cos(phi), np.sin(a)*np.sin(phi), np.full_like(phi, np.cos(a)),
             'k--', lw=1, label=f'pinhole cone ({cfg.PINHOLE_REF_DEG}°)')
    for p in phi[::15]:
        ax2.plot([0, np.sin(a)*np.cos(p)], [0, np.sin(a)*np.sin(p)], [0, np.cos(a)],
                 'k--', lw=0.5)
    # theta = 90 deg (plane z = 0): limit of any camera looking forward
    ax2.plot(np.cos(phi), np.sin(phi), np.zeros_like(phi), color='grey', lw=0.8,
             label='theta = 90°')

    ax2.set_xlim(-1, 1); ax2.set_ylim(-1, 1); ax2.set_zlim(0, 1)
    ax2.set_box_aspect((2, 2, 1))
    ax2.set_xlabel('x'); ax2.set_ylabel('y'); ax2.set_zlabel('z (optical axis)')
    ax2.view_init(elev=-60, azim=-90)          # look roughly along -y, z towards the viewer
    ax2.legend(loc='upper left', fontsize=8)
    ax2.set_title('Rays on the unit sphere (camera frame)')
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap='jet'), ax=ax2, shrink=0.7,
                 label='theta (deg)')

    return saveFigure(fig, fileName)


# s04_essential_matrix

def plotInlierCounts(results, idx, names, fileName):
    n = len(idx)
    C = np.zeros((n, n), int)
    for a, b in itertools.combinations(range(n), 2):
        C[a, b] = C[b, a] = results[(idx[a], idx[b])]['nInliers']
    title = f'E-RANSAC inliers per pair ({cfg.ESS_THRESHOLD_PX} px)'
    return plotMatchCounts(C, [names[k] for k in idx], fileName, title)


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
    return saveFigure(fig, fileName)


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
    return saveFigure(fig, fileName)


# s04b_view_graph

def plotLoopErrors(errors, maxDeg, fileName):
    """Histogram of the triplet rotation loop errors and the acceptance threshold."""
    fig, ax = plt.subplots(figsize=(8, 4))
    top = np.percentile(errors, 95) if len(errors) else 1.0
    ax.hist(np.clip(errors, 0, top), bins=40, color='steelblue')
    ax.axvline(maxDeg, ls='--', color='black', label=f'{maxDeg:g} deg threshold')
    ax.set_xlabel(f'Rotation loop error (deg, clipped at the 95th percentile = {top:.1f})')
    ax.set_ylabel('Triplets')
    ax.set_title(f'{len(errors)} triplets, {np.sum(np.asarray(errors) < maxDeg)} consistent')
    ax.legend()
    return saveFigure(fig, fileName)


# s05_feature_tracks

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
    return saveFigure(fig, fileName)


def plotObsPerImage(obs, nKeypoints, idx, names, fileName):
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(idx))
    ax.bar(x, [nKeypoints[k] for k in idx], color='lightgrey', label='keypoints')
    ax.bar(x, [obs[k] for k in idx], label='keypoints in a track')
    ax.set_xticks(x, [names[k] for k in idx], rotation=90, fontsize=8)
    ax.set_ylabel('count')
    ax.set_title('Track observations per image')
    ax.legend()
    return saveFigure(fig, fileName)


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
    return saveFigure(fig, fileName)


# s06_relative_pose

def setAxes3D(ax, X, T_list):
    """Equal axes around the cameras and the central PLOT_PERCENTILE % of the points."""
    p = (100 - cfg.PLOT_PERCENTILE) / 2
    P = np.hstack([X[:3]] + [T[:3, 3:4] for T in T_list]) if X.shape[1] else \
        np.hstack([T[:3, 3:4] for T in T_list])
    lo, hi = np.percentile(P, p, axis=1), np.percentile(P, 100 - p, axis=1)
    c, r = (lo + hi) / 2, max((hi - lo).max() / 2, 1.0)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')


def plotCandidates(candidates, best, names, i0, j0, fileName):
    fig = plt.figure(figsize=(12, 10))
    for k, (T, X, inFront) in enumerate(candidates):
        ax = fig.add_subplot(2, 2, k + 1, projection='3d')
        T_w_c2 = cvl.invert_transform(T)
        drawRefSystem(ax, np.eye(4), '-', names[i0])
        drawRefSystem(ax, T_w_c2, '-', names[j0])
        ax.scatter(*X[:3, inFront], s=4, c='g')
        ax.scatter(*X[:3, ~inFront], s=4, c='r')
        setAxes3D(ax, X, [np.eye(4), T_w_c2])
        ax.set_title(f'candidate {k}: {inFront.sum()}/{len(inFront)} in front'
                     + ('  <- chosen' if k == best else ''), fontsize=10)
    fig.suptitle('Essential matrix: 4 candidate poses (green: in front of both cameras, red: behind)')
    return saveFigure(fig, fileName)


def plotInitialPair(X, T_w_c1, T_w_c2, triAng, names, i0, j0, fileName):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    drawRefSystem(ax, T_w_c1, '-', names[i0] + ' (world)')
    drawRefSystem(ax, T_w_c2, '-', names[j0])
    sc = ax.scatter(*X[:3], s=5, c=triAng, cmap='viridis')
    fig.colorbar(sc, ax=ax, shrink=0.6, label='triangulation angle (deg)')
    setAxes3D(ax, X, [T_w_c1, T_w_c2])
    ax.set_title(f'Initial pair {names[i0]} - {names[j0]}: {X.shape[1]} points (baseline = 1)')
    return saveFigure(fig, fileName)


# s07_triangulation

def plotMap(X, Xrej, triAng, T_w_c, names, fileName, title='Initial map'):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    for k, T in T_w_c.items():
        drawRefSystem(ax, T, '-', names[k])
    if Xrej.shape[1]:
        ax.scatter(*Xrej[:3], s=4, c='lightgrey', label='rejected')
    sc = ax.scatter(*X[:3], s=5, c=triAng, cmap='viridis', label='kept')
    fig.colorbar(sc, ax=ax, shrink=0.6, label='triangulation angle (deg)')
    setAxes3D(ax, X, list(T_w_c.values()))
    ax.set_title(f'{title}: {X.shape[1]} points, {Xrej.shape[1]} rejected')
    ax.legend()
    return saveFigure(fig, fileName)


def plotReprojection(X_w, T_w_c, kpIdx, xData, images, K, D, names, fileName,
                     title='Reprojection of the initial map (Kannala-Brandt)'):
    """Observed keypoints (circles) vs KB projection of the triangulated points (+)."""
    cams = list(T_w_c)
    fig, axs = plt.subplots(1, len(cams), figsize=(7 * len(cams), 5.5), squeeze=False)
    for ax, k in zip(axs[0], cams):
        x = xData[k][:2, kpIdx[k]]
        xp = cvl.kannalaBrandtProjection(cvl.invert_transform(T_w_c[k]) @ X_w, K, D)[:2]
        ax.imshow(images[k])
        ax.plot(x[0], x[1], 'o', mfc='none', mec='yellow', markersize=6, label='keypoint')
        ax.plot(xp[0], xp[1], '+', color='cyan', markersize=6, label='projected 3D point')
        ax.set_title(names[k])
        ax.axis('off')
    axs[0][0].legend(loc='lower left')
    fig.suptitle(title)
    return saveFigure(fig, fileName)


# s08_bundle_adjustment

def plotBAErrors(errBefore, errAfter, fileName, title='Two-view fisheye bundle adjustment'):
    """Compare Euclidean pixel errors using the same histogram bins."""
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.histogram_bin_edges(np.hstack((errBefore, errAfter)), bins=30)
    ax.hist(errBefore, bins=bins, alpha=0.6, color='tomato', label='Before BA')
    ax.hist(errAfter, bins=bins, alpha=0.6, color='steelblue', label='After BA')
    ax.set_xlabel('Reprojection error (px)')
    ax.set_ylabel('Number of observations')
    ax.set_title(title)
    ax.legend()
    return saveFigure(fig, fileName)


def plotPoseErrors(before, after, inliers, threshold, fileName):
    """Compare pose errors for all candidate observations, including rejected ones."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ids = np.arange(len(after))
    ax.scatter(ids, before, marker='x', color='grey', label='EPnP')
    ax.scatter(ids[inliers], after[inliers], color='green', label='Refined inliers')
    ax.scatter(ids[~inliers], after[~inliers], color='tomato', label='Rejected')
    ax.axhline(threshold, ls='--', color='black', label=f'{threshold:g} px threshold')
    ax.set_xlabel('Observation index')
    ax.set_ylabel('Reprojection error (px)')
    ax.legend()
    return saveFigure(fig, fileName)


def plotMapExpansion(X_initial, X_new, poses, names, fileName):
    """Distinguish the original map from points added by the third camera."""
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection='3d')
    for k, T in poses.items():
        drawRefSystem(ax, T, '-', names[k])
    ax.scatter(*X_initial[:3], s=8, color='steelblue', label=f'Initial ({X_initial.shape[1]})')
    ax.scatter(*X_new[:3], s=15, color='darkorange', label=f'New ({X_new.shape[1]})')
    setAxes3D(ax, np.hstack((X_initial, X_new)), list(poses.values()))
    ax.set_title('Three-camera map before joint optimisation')
    ax.legend()
    return saveFigure(fig, fileName)


def plotOptimisedMap(X_w, poses, names, fileName):
    """Show the jointly optimised cameras and points in the original world frame."""
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection='3d')
    for k, T in poses.items():
        drawRefSystem(ax, T, '-', names[k])
    ax.scatter(*X_w[:3], s=10, color='steelblue')
    setAxes3D(ax, X_w, list(poses.values()))
    ax.set_title(f'After bundle adjustment: {len(poses)} cameras, {X_w.shape[1]} points')
    return saveFigure(fig, fileName)


def plotReconstructionProgress(history, fileName):
    """Show map growth and the effect of each global adjustment."""
    cameras = [row['cameras'] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(cameras, [row['points'] for row in history], 'o-')
    left.set_ylabel('Reconstructed points')
    right.plot(cameras, [row['rmse_before_px'] for row in history], 'o-', label='Before BA')
    right.plot(cameras, [row['rmse_after_px'] for row in history], 'o-', label='After BA')
    right.set_ylabel('Reprojection RMSE (px)')
    right.legend()
    for ax in (left, right):
        ax.set_xticks(cameras)
        ax.set_xlabel('Registered cameras')
        ax.grid(alpha=0.25)
    return saveFigure(fig, fileName)
