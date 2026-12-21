"""
s03_unprojection.py - Step 3: unproject keypoints to rays.

Every keypoint (pixel) of every image is converted into a unit ray in its camera
frame with the Kannala-Brandt model (Lab 5: kannalaBrandtUnprojection).
From here on the geometry works with rays, not pixels: with a ~160 deg field of
view, normalised pinhole coordinates (x/z, y/z) blow up near the image edge.

Rays are computed per keypoint, so column k of v<i>.txt is keypoint k of
x<i>Data.txt and the match indices of step 2 apply to the rays unchanged.

Checks (no ground truth needed):
    - round trip: kannalaBrandtProjection(v) must give back the keypoint pixels
    - unit norm:  ||v|| = 1

Output: results/s03_unprojection/
    rays/v<i>.txt     (3xN) unit rays of image i, same column order as x<i>Data.txt
    rayAngles.png     histogram of the ray angle theta + keypoints coloured by theta
    rays3D.png        one image and its rays in 3D (camera frame)
    results/tables/s03_unprojection.csv
"""
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors

import config as cfg
import cvLibrary as cvl
import plotUtils as pu
import s01_dataset
import s02_matching

OUT_DIR = cfg.stepDir('s03_unprojection')
RAY_DIR = OUT_DIR / 'rays'


# ======================================================================
# Unprojection and checks
# ======================================================================
def unprojectAll(xData, K, D):
    """Lab 5 unprojection of the keypoints of every image -> list of (3xN) unit rays."""
    return [cvl.kannalaBrandtUnprojection(x, K, D) for x in xData]


def rayAngles(v):
    """Angle theta (deg) between each ray and the optical axis: theta = arccos(v_z)."""
    return np.degrees(np.arccos(np.clip(v[2], -1.0, 1.0)))


def roundTripError(v, x, K, D):
    """
    Project the rays back (Lab 5 kannalaBrandtProjection) and compare with the
    original pixels. The projection only depends on the direction, so the unit
    ray can be used as the 3D point.
     -output:
         err: (N,) error in pixels (should be ~1e-10).
    """
    xProj = cvl.kannalaBrandtProjection(v, K, D)
    return np.linalg.norm(xProj[:2] - x[:2], axis=0)


# ======================================================================
# Figures
# ======================================================================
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

    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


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
    pu.drawRefSystem(ax2, np.eye(4), '-', 'C')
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
    K, D, names, images = ds['K'], ds['D'], ds['names'], ds['images']
    xData = s02_matching.load()['xData']

    t0 = time.perf_counter()
    v = unprojectAll(xData, K, D)
    elapsed = time.perf_counter() - t0

    # ---- checks
    theta = [rayAngles(vi) for vi in v]
    rtErr = [roundTripError(vi, xi, K, D) for vi, xi in zip(v, xData)]
    normErr = [np.abs(np.linalg.norm(vi, axis=0) - 1).max() for vi in v]

    # ---- save (txt like the labs)
    RAY_DIR.mkdir(exist_ok=True)
    for i, vi in enumerate(v):
        np.savetxt(RAY_DIR / f'v{i}.txt', vi)

    rows = [{'image': names[i], 'keypoints': v[i].shape[1],
             'theta_max_deg': round(float(theta[i].max()), 2),
             f'pct_over_{cfg.PINHOLE_REF_DEG}deg': round(100 * float((theta[i] > cfg.PINHOLE_REF_DEG).mean()), 1),
             'pct_over_60deg': round(100 * float((theta[i] > 60).mean()), 1),
             'pct_over_70deg': round(100 * float((theta[i] > 70).mean()), 1),
             'roundtrip_max_px': float(rtErr[i].max())}
            for i in range(len(v))]
    saveTable(rows, cfg.TABLES_DIR / 's03_unprojection.csv')

    # ---- summary
    allTheta = np.concatenate(theta)
    print(f'Rays: {allTheta.size} in {len(v)} images')
    print(f'theta: max {allTheta.max():.1f} deg, '
          f'{100*(allTheta > cfg.PINHOLE_REF_DEG).mean():.1f} % > {cfg.PINHOLE_REF_DEG} deg, '
          f'{100*(allTheta > 60).mean():.1f} % > 60 deg, {100*(allTheta > 70).mean():.1f} % > 70 deg')
    print(f'Round trip (unproject -> project): max error {max(e.max() for e in rtErr):.2e} px')
    print(f'Unit norm: max | ||v|| - 1 | = {max(normErr):.2e}')
    print(f'Step 3 done in {elapsed:.2f} s ({1e3*elapsed/allTheta.size:.3f} ms/ray)')

    # ---- figures
    i = cfg.RAYS_PLOT_IMAGE
    plotRayAngles(theta, images[i], xData[i], theta[i], f'{names[i]}: keypoints coloured by theta',
                  OUT_DIR / 'rayAngles.png')
    plotRays3D(images[i], xData[i], v[i], theta[i], names[i], OUT_DIR / 'rays3D.png',
               cfg.RAYS_PLOT_N, cfg.SEED)
    if show:
        plt.show()
    plt.close('all')


def load():
    """
    Read the step 3 output.
     -output: dict with
         v: list of (3xN_i) unit rays, one per image (column k = keypoint k of x<i>Data).
    """
    n = len(np.loadtxt(s01_dataset.OUT_DIR / 'imageList.txt', dtype=str, ndmin=2))
    return {'v': [np.loadtxt(RAY_DIR / f'v{i}.txt', ndmin=2) for i in range(n)]}


if __name__ == '__main__':
    run(show=True)
