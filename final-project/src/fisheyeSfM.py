"""
fisheyeSfM.py - New functions of the final project: SfM with a fisheye
(Kannala-Brandt) camera, working with unit rays instead of pixels.

Built on top of cvLibrary.py (the lab library): lab functions are reused,
not copied. Each function says which lab method it adapts.
"""
import numpy as np

import cvLibrary as cvl


#########################################################################
#--Two-view geometry with rays (step 4)
#########################################################################
def essentialFromRays(v1, v2):
    """
    Eight-point estimation of the essential matrix from unit rays (Lab 2, with rays).
    Epipolar constraint with rays:  v2^T @ E_21 @ v1 = 0. Each match gives one
    linear equation in the 9 entries of E: row kron(v2, v1) of A, then A e = 0 by SVD.
    No Hartley normalisation: rays already have unit norm (it exists to fix
    pixel coordinates ~1000 next to a 1), and dividing by v_z would blow up
    for rays near 90 deg.
    Then the essential constraint is enforced: singular values (1, 1, 0).
     -input:
         v1, v2: (3xN) unit rays of the matches in camera 1 and camera 2, N >= 8.
     -output:
         E_21: (3x3) essential matrix (unit Frobenius norm), or None if the
               sample is degenerate (rank(A) < 8).
    """
    A = np.einsum('in,jn->nij', v2, v1).reshape(-1, 9)   # row k = kron(v2_k, v1_k)
    _, S, Vt = np.linalg.svd(A)
    if S[min(7, len(S) - 1)] < 1e-12:                    # degenerate sample
        return None
    E = Vt[-1].reshape(3, 3)

    U, _, Vt = np.linalg.svd(E)
    E = U @ np.diag([1.0, 1.0, 0.0]) @ Vt
    return E / np.linalg.norm(E)


def essentialResidualsRays(E_21, v1, v2):
    """
    Symmetric angular epipolar error for EACH match (Lab 3 residual, with rays).
    n2 = E_21 v1 is the normal of the epipolar plane in camera 2; the error of v2 is
    its angle to that plane: asin(|v2 . n2| / ||n2||). Same in camera 1 with
    n1 = E_21^T v2. The two angles are averaged, as in fundamentalResiduals.
    (Fisheye epipolar "lines" are curves, so a point-line distance in pixels does
    not apply; the angle to the epipolar plane does.)
     -input:
         E_21: (3x3) essential matrix.
         v1, v2: (3xN) unit rays.
     -output:
         err: (N,) error in radians.
    """
    n2 = E_21 @ v1
    n1 = E_21.T @ v2
    s2 = np.abs(np.sum(v2 * n2, axis=0)) / np.linalg.norm(n2, axis=0)
    s1 = np.abs(np.sum(v1 * n1, axis=0)) / np.linalg.norm(n1, axis=0)
    return 0.5 * (np.arcsin(np.clip(s1, 0, 1)) + np.arcsin(np.clip(s2, 0, 1)))


def ransacEssentialRays(v1, v2, threshold, P=0.999, maxAttempts=20000, seed=0):
    """
    RANSAC for E with rays: the Lab 3 generic ransac() with the eight-point on rays
    and the angular residual, then a least-squares refit with all the inliers
    (as ransacFundamental). The refit is kept only if it does not lose inliers.
     -input:
         v1, v2: (3xN) unit rays of the matches.
         threshold: inlier threshold in radians.
     -output:
         E_21: (3x3) essential matrix, or None if not enough matches.
         inliers: (N,) boolean mask.
    """
    N = v1.shape[1]
    if N < 8:
        return None, np.zeros(N, bool)
    E, inliers, _ = cvl.ransac(v1, v2, 8, essentialFromRays, essentialResidualsRays,
                               threshold, P=P, maxAttempts=maxAttempts, seed=seed)
    if E is None or inliers.sum() < 8:
        return None, np.zeros(N, bool)

    E_ls = essentialFromRays(v1[:, inliers], v2[:, inliers])
    if E_ls is not None:
        inliers_ls = essentialResidualsRays(E_ls, v1, v2) < threshold
        if inliers_ls.sum() >= inliers.sum():
            E, inliers = E_ls, inliers_ls
    return E, inliers


def rotationFromRays(v1, v2):
    """
    Best pure rotation between two sets of rays (Kabsch / orthogonal Procrustes):
        R_21 = argmin sum ||v2 - R v1||^2,  M = v2 v1^T = U S V^T,
        R_21 = U diag(1, 1, det(U V^T)) V^T
     -input:
         v1, v2: (3xN) unit rays.
     -output:
         R_21: (3x3) rotation.
    """
    U, _, Vt = np.linalg.svd(v2 @ v1.T)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def parallaxAngles(v1, v2):
    """
    Parallax of each match: angle (deg) between v2 and R_21 v1 after removing the
    best pure rotation. A pure rotation gives ~0 for every match (no baseline,
    no triangulation); a translation leaves angles that depend on the depth.
     -output:
         ang: (N,) degrees.
    """
    R = rotationFromRays(v1, v2)
    c = np.clip(np.sum((R @ v1) * v2, axis=0), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def epipolarCurve(E_21, v1, K, D, nSamples=720, minCos=0.02):
    """
    Epipolar curve in image 2 of ray v1 (fisheye version of the Lab 2 epipolar line).
    The epipolar plane in camera 2 has normal n = E_21 v1; its directions
    d(phi) = cos(phi) a + sin(phi) b  (a, b orthonormal basis of the plane) are
    projected with the Kannala-Brandt model (Lab 5). Only directions in front of the
    camera (d_z > minCos) are kept.
     -input:
         E_21: (3x3); v1: (3,) ray in camera 1; K, D: calibration.
     -output:
         x: (2xM) pixels of the curve, with NaN columns where it is interrupted
            (so that plt.plot does not join separate pieces).
    """
    n = E_21 @ v1
    n = n / np.linalg.norm(n)
    a = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    phi = np.linspace(0, 2*np.pi, nSamples, endpoint=False)
    d = np.outer(a, np.cos(phi)) + np.outer(b, np.sin(phi))       # 3 x nSamples
    x = cvl.kannalaBrandtProjection(d, K, D)[:2]
    x[:, d[2] <= minCos] = np.nan
    return x
