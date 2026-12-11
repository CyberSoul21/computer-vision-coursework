#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratories 1, 2 and 3
#
# Title: Shared library of computer vision functions used in the laboratories
#        Lab 1: rigid transformations, camera projection, 2D lines
#        Lab 2: triangulation, fundamental/essential matrix, two-view SfM,
#               homographies (Hartley-normalized DLT and eight-point method)
#        Lab 3: generic RANSAC for homography and fundamental matrix estimation
#
#####################################################################################
#####################################################################################
#
# Authors: Wilson Javier Almario, 962449
# Date: 13 November 2026
#
#####################################################################################

import matplotlib.pyplot as plt
import scipy.linalg as scAlg
import scipy.optimize as scOptim
import numpy as np
import cv2

DATA_LAB_1 = 'data/'
DATA_LAB = 'data/'

#########################################################################
#--Lab 01--
#########################################################################
def assemble_transform(R:np.ndarray,t:np.ndarray) -> np.ndarray:
    """Construct a 4x4 homogeneous rigid transformation from R and t."""
    T = np.eye(4)
    T[:3,:3] = R
    T[:3,3] = np.array(t).reshape(3)
    return T

def invert_transform(T: np.ndarray) -> np.ndarray:
    """
    Invert a 4x4 homogeneous rigid transformation matrix (SE3).

    Args:
        T: 4x4 homogeneous transformation matrix.

    Returns:
        T_inv: 4x4 inverse transformation matrix.
    """
    R = T[:3, :3]
    t = T[:3, 3]

    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t

    return T_inv

def  computeProjectionFromKRT(Kc:np.ndarray,R_wc:np.ndarray,t_wc:np.ndarray)-> np.ndarray:
    # Return 3x4 camera Matrix
    R_cw = R_wc.T
    t_cw = -R_cw @ t_wc
    t_cw = t_cw.reshape(3,1)
    P = Kc @ np.hstack((R_cw,t_cw))

    return P

def computeProjectionMatrix(K: np.ndarray, T_cw: np.ndarray) -> np.ndarray:
    """
    Compute a 3x4 camera projection matrix.

    Args:
        K: 3x3 camera intrinsic matrix.
        T_cw: 4x4 transformation from world to camera coordinates.

    Returns:
        P: 3x4 projection matrix.
    """
    I = np.hstack((np.eye(3), np.zeros((3, 1))))
    P = K @ I @ T_cw

    return P

def projectPoints(P:np.ndarray,X:np.ndarray) -> np.ndarray:
    """
    Project 3D Points into an image

    Args:
        P: 3x4
        X: 4xN
    Returns:
        x: 2xN Dehomogenize.
    """
    S = P @ X              # 3xN (s*u, s*v, s)
    uv = S[:2,:] / S[2:,:] # # divide each row by s, Dehomogenize
    return uv

def lineFromPoints(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Compute the homogeneous 2D line through two points.

    Args:
        p1: Homogeneous 2D point.
        p2: Homogeneous 2D point.

    Returns:
        l: Homogeneous line coefficients (a, b, c).
    """
    p1 = np.asarray(p1).reshape(3)
    p2 = np.asarray(p2).reshape(3)

    l = np.cross(p1, p2)

    return l

def fit_line_with_svd(X):  # X is 3xN homogeneous points (like x or xGT)
    A = X.T                 # N x 3
    u, s, vh = np.linalg.svd(A, full_matrices=True)
    l = vh[-1, :]           # (a,b,c)
    return u, s, vh, l   
#########################################################################

#########################################################################
#--Lab 02--
#########################################################################
#***********************************************************************
#+++Fundamental
#***********************************************************************
def drawLine(l, color='r', lWidth=1):
    p_l_y = np.hstack((0, -l[2] / l[1]))
    p_l_x = np.hstack((-l[2] / l[0], 0))
    plt.plot([p_l_y[0], p_l_x[0]], [p_l_y[1], p_l_x[1]], color, linewidth=lWidth)

def triangulatePoints(P1, P2, x1, x2):
    """
    Triangulate 3D points from two views with the linear (DLT) method.
    For each correspondence, the projection x ~ P @ X gives two linear equations per view:
        u * P[2,:] - P[0,:]  ->  (u * p3 - p1) @ X = 0
        v * P[2,:] - P[1,:]  ->  (v * p3 - p2) @ X = 0
    Stacking both views gives A (4x4) @ X = 0, solved by SVD (last row of Vh).
    All N points are solved at once (batched SVD).
     -input:
         P1: (3x4) projection matrix of camera 1 (K @ [R|t], world -> image 1).
         P2: (3x4) projection matrix of camera 2 (K @ [R|t], world -> image 2).
         x1: (2xN or 3xN) pixel points in image 1 (only the first two rows are used).
         x2: (2xN or 3xN) corresponding pixel points in image 2.
     -output:
         X: (3xN) triangulated points in Euclidean world coordinates.
    """
    u1, v1 = x1[0, :], x1[1, :]
    u2, v2 = x2[0, :], x2[1, :]

    # Two equations per view, one (2x4) block per point -> (N, 2, 4)
    A1 = np.stack([u1[:, None] * P1[2, :] - P1[0, :],
                   v1[:, None] * P1[2, :] - P1[1, :]], axis=1)
    A2 = np.stack([u2[:, None] * P2[2, :] - P2[0, :],
                   v2[:, None] * P2[2, :] - P2[1, :]], axis=1)
    A = np.concatenate([A1, A2], axis=1)            # (N, 4, 4)

    # Solve A @ X = 0 for each point: last row of Vh -> (N, 4)
    _, _, vh = np.linalg.svd(A)
    X_h = vh[:, -1, :].T                            # (4, N) homogeneous

    # Homogeneous -> Euclidean
    return X_h[0:3, :] / X_h[3, :]


def plotEpipolarLinesInteractive(img1, img2, F_21, e1=None, e2=None, lineStyle='--',
                                 colors=('r', 'g', 'b', 'c', 'm', 'y'),title=None):
    """
    Click points in image 1 and draw their epipolar lines in image 2.
    Press Enter (or right-click) to finish.
     -input:
         img1, img2: images.
         F_21: (3x3) fundamental matrix mapping points in image 1 to lines in image 2 (l2 = F_21 @ x1).
         e1: (3,) epipole in image 1 (homogeneous, e1[2] = 1). If given, drawn in image 1.
         e2: (3,) epipole in image 2 (homogeneous, e2[2] = 1). If given, drawn in image 2;
             all epipolar lines in image 2 should pass through it.
         lineStyle: matplotlib line style of the epipolar lines: '-', '--', ':', '-.'.
         colors: colors cycled for each point/line pair.
     -output:
         x1: (3xN) clicked points in homogeneous coordinates.
         l2: (3xN) corresponding epipolar lines in image 2.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    if title is not None:
        fig.suptitle(title, fontsize=14)
    ax1.imshow(img1); ax1.set_title("Click points in image 1 (Enter to finish)")
    ax2.imshow(img2); ax2.set_title("Epipolar lines in image 2")

    # Draw the epipoles (skipped if at infinity, e[2] ~ 0)
    for ax, e, name in ((ax1, e1, 'e1'), (ax2, e2, 'e2')):
        if e is not None and abs(e[2]) > 1e-10:
            ax.plot(e[0] / e[2], e[1] / e[2], 'o', color='blue',
                    markeredgecolor='k', markersize=10)
            ax.text(e[0] / e[2] + 10, e[1] / e[2] - 10, name, color='blue')

    points, lines = [], []
    k = 0
    while True:
        plt.sca(ax1)
        pts = plt.ginput(1, timeout=0)
        if not pts:
            break
        u1, v1 = pts[0]
        c = colors[k % len(colors)]

        x1 = np.array([u1, v1, 1.0])
        l2 = F_21 @ x1

        ax1.plot(u1, v1, 'x', color=c, markersize=10)
        plt.sca(ax2)
        drawLine(l2, c + lineStyle)     # e.g. 'r--' (dashed) or 'r:' (dotted)
        ax2.set_xlim(0, img2.shape[1]); ax2.set_ylim(img2.shape[0], 0)
        plt.draw()

        points.append(x1)
        lines.append(l2)
        k += 1

    plt.show(block=True)
    return np.array(points).T, np.array(lines).T

def skew(t):
    """
    Build the skew-symmetric matrix [t]x of a 3D vector, such that
    [t]x @ v == np.cross(t, v) for any 3D vector v.
     -input:
         t: (3,) vector (tx, ty, tz).
     -output:
         (3x3) skew-symmetric matrix:
             [  0  -tz   ty ]
             [ tz    0  -tx ]
             [-ty   tx    0 ]
    """    
    tx, ty, tz = t
    return np.array([
        [0, -tz, ty],
        [tz, 0, -tx],
        [-ty, tx, 0]
    ])

def essentialFromGroundTruth(T_wc1,T_wc2):
    """
    Compute the essential matrix E_21 from the ground-truth poses of two cameras.
    E_21 satisfies the epipolar constraint x2^T @ E_21 @ x1 = 0, where x1 and x2
    are corresponding points in normalized (calibrated) coordinates of camera 1 and 2.
        E_21 = [t_21]x @ R_21
    with (R_21, t_21) the relative pose that maps points from camera 1 to camera 2
    (T_21 = T_c2_c1 = inv(T_w_c2) @ T_w_c1).
     -input:
         T_wc1: (4x4) pose of camera 1 in the world frame (T_w_c1).
         T_wc2: (4x4) pose of camera 2 in the world frame (T_w_c2).
     -output:
         E_21: (3x3) essential matrix, defined up to scale.
    """
    T_21 = np.linalg.inv(T_wc2) @ T_wc1  # T_c2_c1: maps points camera 1 -> camera 2
    #T_12 = np.linalg.inv(T_wc1) @ T_wc2 # T_c1_c2 (= T_12): maps points camera 2 -> camera 1

    R_21 = T_21[:3,:3]
    t_21  = T_21[:3,3]

    tx = skew(t_21)

    #Essesntial Matrix
    E_21 = tx @ R_21
    
    # Optional normalization (E is defined up to scale)
    E_21 /= np.linalg.norm(E_21)

    return E_21

def fundamentalMatrixFromEssential(E,K_c1,K_c2):
    """
    Compute the fundamental matrix F_21 from the Essential matrix E_21.
    F_21 satisfies the epipolar constraint x2^T @ F_21 @ x1 = 0, where x1 and x2
    are corresponding points in pixel (homogeneous) coordinates of image 1 and 2.
        F_21 = K_c2^-T @ E_21 @ K_c1^-1

     -input:
         E: (3x3) essential matrix, defined up to scale.
         K_c1: (3x3) Camera intrinsic parameter for camera 1.
         K_c2: (3x3) Camera intrinsic parameter for camera 2.
     -output:
         F: (3x3) Fundamental matrix, normalized to unit Frobenius norm.
    """
    F = np.linalg.inv(K_c2.T) @ E @ np.linalg.inv(K_c1)
    F /= np.linalg.norm(F)
    return F

#-----------------------------------------------------------------------
# Hartley normalization
#-----------------------------------------------------------------------
# Why: the DLT (homography) and the eight-point method (F) solve A @ h = 0 with
# the SVD, and A is built from products of pixel coordinates. With pixels of
# order 10^2 - 10^3, the columns of A range from 1 (the constant term) to
# ~10^5 - 10^6 (u2*u1, v2*v1...). A is badly conditioned: the smallest singular
# vector is dominated by the large columns and a little noise in the points
# changes the solution a lot (Hartley, "In defense of the eight-point
# algorithm", 1997). For F the effect is serious; for H it is milder.
#
# How: before building A, each image's points are transformed with a similarity
# T (translation + isotropic scale) so that
#     - their centroid is at the origin, and
#     - their mean distance to the origin is sqrt(2)
#       (the "average" point becomes ~(1, 1, 1), all columns of A are ~1).
#     x1n = T1 @ x1,   x2n = T2 @ x2
# The model is estimated with the normalized points and then the normalization
# is undone (T is invertible, so the problem is the same, only better posed):
#     Homography:  x2n ~ Hn @ x1n   ->  T2 x2 ~ Hn T1 x1   ->  H = T2^-1 @ Hn @ T1
#     Fundamental: x2n^T Fn x1n = 0 ->  x2^T (T2^T Fn T1) x1 = 0 ->  F = T2^T @ Fn @ T1
# For F, rank 2 is enforced on Fn (before undoing the normalization).
#-----------------------------------------------------------------------
def normalizationMatrix(x):
    """
    Hartley normalization matrix of a set of image points.
     -input:
         x: (2xN or 3xN) pixel points.
     -output:
         T: (3x3) similarity such that the points T @ x have their centroid at
            the origin and mean distance sqrt(2) to it:
                [ s  0  -s*cx ]
                [ 0  s  -s*cy ]      s = sqrt(2) / mean distance to the centroid
                [ 0  0    1   ]
    """
    p = toPixels(x)
    c = np.mean(p, axis=1)                                      # centroid (cx, cy)
    meanDist = np.mean(np.linalg.norm(p - c[:, None], axis=0))
    s = np.sqrt(2) / max(meanDist, 1e-12)                       # avoid / 0 (all points equal)
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1]])


def fundamentalFromEightPoints(x1, x2):
    """
    Estimate the fundamental matrix F_21 with the normalized eight-point method.
    Each correspondence gives one equation x2^T @ F_21 @ x1 = 0, linear in the
    9 entries of F_21. Stacking N >= 8 of them gives A @ f = 0, solved by SVD.
    Rank 2 is then enforced (smallest singular value set to 0).
    The points are normalized first (see normalizationMatrix).
     -input:
         x1: (2xN or 3xN) pixel points in image 1, N >= 8.
         x2: (2xN or 3xN) corresponding pixel points in image 2.
     -output:
         F_21: (3x3) fundamental matrix of rank 2, normalized to unit Frobenius norm.
    """
    # 0. Hartley normalization of each image's points
    T1, T2 = normalizationMatrix(x1), normalizationMatrix(x2)
    p1 = T1 @ np.vstack((toPixels(x1), np.ones((1, x1.shape[1]))))
    p2 = T2 @ np.vstack((toPixels(x2), np.ones((1, x2.shape[1]))))

    # 1. Build A (N x 9): one row per correspondence (normalized coordinates)
    u1, v1 = p1[0], p1[1]
    u2, v2 = p2[0], p2[1]
    ones = np.ones_like(u1)
    A = np.stack([u2*u1, u2*v1, u2,
                  v2*u1, v2*v1, v2,
                  u1,    v1,    ones], axis=1)

    # 2. Solve A f = 0 -> last row of Vh (smallest singular value)
    _, _, vh = np.linalg.svd(A)
    F_n = vh[-1, :].reshape(3, 3)

    # 3. Enforce rank(F) = 2 (on the normalized F)
    U, S, Vt = np.linalg.svd(F_n)
    S[-1] = 0
    F_n = U @ np.diag(S) @ Vt

    # 4. Undo the normalization: F = T2^T @ F_n @ T1
    F_21 = T2.T @ F_n @ T1

    F_21 /= np.linalg.norm(F_21)
    return F_21

def essentialFromEightPoints(x1, x2, K_c1, K_c2):
    """
    Estimate the essential matrix E_21 with the (linear) eight-point method.
    Pixel points are first converted to normalized coordinates (x_n = K^-1 @ x),
    where the epipolar constraint reads x2n^T @ E_21 @ x1n = 0. The linear system
    is the same as for F, so fundamentalFromEightPoints is reused on normalized points.
    Then the essential-matrix constraint is enforced: singular values (1, 1, 0).
     -input:
         x1: (3xN) homogeneous pixel points in image 1, N >= 8.
         x2: (3xN) corresponding homogeneous pixel points in image 2.
         K_c1: (3x3) intrinsic calibration matrix of camera 1.
         K_c2: (3x3) intrinsic calibration matrix of camera 2.
     -output:
         E_21: (3x3) essential matrix, normalized to unit Frobenius norm.
    """
    #from sympy import symbols
    #u1, u2, v1, v2 = symbols('u1,u2,v1,v2')
    #u1, u2, v1, v2 = symbols('u1,u2,v1,v2')
    #e11,e12,e13,e21,e22,e23,e31,e32,e33=symbols('e11,e12,e13,e21,e22,e23,e31,e32,e33')
    #P1 = np.array([u1,v1,1])
    #P2 = np.array([u2,v2,1])
    #E = np.array([[e11,e12,e13],[e21,e22,e23],[e31,e32,e33]])
    #P2.T @ E @ P1 = 0
    #QxE =0
    #But we can define
    #E = np.ones((3,3))
    #Then:
    #Q =  x2.T @ E @ x1 

    # 1. Pixels -> normalized coordinates
    x1n = np.linalg.inv(K_c1) @ x1
    x2n = np.linalg.inv(K_c2) @ x2

    # 2. Same linear solve as for F (A f = 0 + rank 2)
    E_21 = fundamentalFromEightPoints(x1n, x2n)

    # 3. Enforce essential-matrix constraints: singular values (1, 1, 0)
    U, _, Vt = np.linalg.svd(E_21)
    E_21 = U @ np.diag([1, 1, 0]) @ Vt

    E_21 /= np.linalg.norm(E_21)
    return E_21

def computeEpipoles(F_21, eps=1e-10):
    """
    Compute the epipoles of both images from the fundamental matrix F_21.
        e1: right null vector of F_21  ->  F_21 @ e1 = 0     (last row of Vt)
        e2: left null vector of F_21   ->  e2^T @ F_21 = 0   (last column of U)
    e1 is the projection of camera 2's centre in image 1, and e2 the projection
    of camera 1's centre in image 2. All epipolar lines of an image pass through its epipole.
     -input:
         F_21: (3x3) fundamental matrix of rank 2 (x2^T @ F_21 @ x1 = 0).
         eps: threshold below which the third coordinate is considered 0.
     -output:
         e1: (3,) epipole in image 1, homogeneous with e1[2] = 1
             (left unnormalized if the epipole is at infinity, e1[2] ~ 0).
         e2: (3,) epipole in image 2, same convention.
    """
    U, _, Vt = np.linalg.svd(F_21)
    e1 = Vt[-1, :]
    e2 = U[:, -1]

    # Convert to pixel coordinates (only if the epipole is not at infinity)
    if abs(e1[2]) > eps:
        e1 = e1 / e1[2]
    if abs(e2[2]) > eps:
        e2 = e2 / e2[2]

    return e1, e2

def essentialFromFundamental(F,Kc1,Kc2):

    """
    Compute the essential matrix E_21 from the fundamental matrix F_21.
    Inverse of F_21 = Kc2^-T @ E_21 @ Kc1^-1, i.e.
        E_21 = Kc2^T @ F_21 @ Kc1
    E_21 satisfies x2n^T @ E_21 @ x1n = 0 with x1n, x2n in normalized
    coordinates (x_n = K^-1 @ x_pixels).
     -input:
         F: (3x3) fundamental matrix F_21 (x2^T @ F_21 @ x1 = 0 in pixels).
         Kc1: (3x3) intrinsic calibration matrix of camera 1.
         Kc2: (3x3) intrinsic calibration matrix of camera 2.
     -output:
         E: (3x3) essential matrix E_21 with singular values (sigma, sigma, 0),
            defined up to scale.
    """
    E = Kc2.T @ F @ Kc1
    # A valid essential matrix E = [t]x @ R has singular values (sigma, sigma, 0):
    # [t]x has singular values (|t|, |t|, 0) and the rotation R does not change them.
    # With noisy data (e.g. F from the eight-point method) the product above is only
    # approximately essential, e.g. (1.02, 0.97, 0.003). We project it onto the
    # closest valid essential matrix (in Frobenius norm): keep U and Vt, set the two
    # largest singular values to their mean and the smallest to 0. This is needed so
    # that the epipoles exist (rank 2) and E can be decomposed into R and t.
    U, S, Vt = np.linalg.svd(E)
    sigma = (S[0] + S[1]) / 2
    E = U @ np.diag([sigma, sigma, 0]) @ Vt
    return E

def decomposeEssential(E_21):
    """
    Decompose the essential matrix E_21 into the four possible relative poses.
    E_21 = U diag(1,1,0) Vt  ->  R = U W Vt or U W^T Vt,  t = +-U[:, 2]
     -input:
         E_21: (3x3) essential matrix.
     -output:
         T_list: list of four (4x4) candidate transformations T_c2_c1.
                 t has unit norm (scale cannot be recovered from E).
    """
    U, _, Vt = np.linalg.svd(E_21)

    # Ensure R = U W Vt is a rotation (det = +1), not a reflection
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1

    W = np.array([[0, -1, 0],
                  [1,  0, 0],
                  [0,  0, 1]])

    R_list = [U @ W @ Vt, U @ W.T @ Vt]
    t = U[:, -1]
    t_list = [t, -t]

    T_list = []
    for R in R_list:
        for t in t_list:
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = t
            T_list.append(T)
    return T_list


def recoverPoseFromEssential(E_21, K_c1, K_c2, x1, x2):
    """
    Recover the relative pose T_21 (camera 1 -> camera 2) from the essential matrix.
    Among the four candidates of decomposeEssential, keep the one that places the
    most triangulated points in front of both cameras (cheirality: depth Z > 0).
    Camera 1 is the reference frame: P1 = K_c1 [I | 0].
     -input:
         E_21: (3x3) essential matrix (x2n^T @ E_21 @ x1n = 0).
         K_c1: (3x3) intrinsic calibration matrix of camera 1.
         K_c2: (3x3) intrinsic calibration matrix of camera 2.
         x1: (2xN or 3xN) pixel points in image 1.
         x2: (2xN or 3xN) corresponding pixel points in image 2.
     -output:
         T_21: (4x4) transformation T_c2_c1 (points in camera 1 -> camera 2),
               translation up to scale (unit norm).
         X: (3xN) triangulated points in camera 1 coordinates for the chosen T_21.
    """
    P1 = K_c1 @ np.hstack([np.eye(3), np.zeros((3, 1))])

    best_score, T_21, X_best = -1, None, None
    for T in decomposeEssential(E_21):
        P2 = computeProjectionMatrix(K_c2, T)
        X = triangulatePoints(P1, P2, x1, x2)          # camera 1 frame
        X_c2 = T[:3, :3] @ X + T[:3, 3:4]              # camera 2 frame

        # Cheirality: in front of BOTH cameras
        score = np.sum((X[2, :] > 0) & (X_c2[2, :] > 0))
        if score > best_score:
            best_score, T_21, X_best = score, T, X

    return T_21, X_best


def alignToWorld(T_21, X_c1, T_w_c1, scale):
    """
    Express a two-view reconstruction (relative to camera 1, unknown scale) in the
    world frame of the ground truth, so both can be compared directly.
    The scale cannot be recovered from E (||t_21|| = 1), so it is taken from the
    ground truth (true baseline). Then everything is moved from camera 1 to world
    with the known pose of camera 1:
        X_w   = T_w_c1 @ (scale * X_c1)
        T_w_c2 = T_w_c1 @ inv(T_21 with t scaled)
     -input:
         T_21: (4x4) estimated T_c2_c1, translation with unit norm.
         X_c1: (3xN) triangulated points in camera 1 coordinates (same unit scale).
         T_w_c1: (4x4) ground-truth pose of camera 1 in the world frame.
         scale: true baseline length ||t_21_gt|| (world units).
     -output:
         T_w_c2_est: (4x4) estimated pose of camera 2 in the world frame.
         X_w_est: (3xN) estimated 3D points in the world frame.
    """
    # 1. Fix the scale: translation and points scale together
    T_21_s = T_21.copy()
    T_21_s[:3, 3] *= scale
    X_c1_s = scale * X_c1

    # 2. Camera 1 frame -> world frame
    T_w_c2_est = T_w_c1 @ np.linalg.inv(T_21_s)
    X_c1_h = np.vstack((X_c1_s, np.ones((1, X_c1_s.shape[1]))))
    X_w_est = (T_w_c1 @ X_c1_h)[:3, :]

    return T_w_c2_est, X_w_est


def rotationError(R_est, R_gt):
    """
    Angular error between two rotations (geodesic distance on SO(3)).
    R_err = R_est^T @ R_gt is the residual rotation that takes the estimate to the
    ground truth (identity if both are equal). Its rotation angle is
        theta = arccos((trace(R_err) - 1) / 2)
     -input:
         R_est: (3x3) estimated rotation matrix.
         R_gt: (3x3) ground-truth rotation matrix.
     -output:
         theta: rotation error in degrees (0 = perfect).
    """
    R_err = R_est.T @ R_gt
    # Clip: round-off can push the value slightly outside [-1, 1] -> arccos gives NaN
    cos_theta = np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def translationDirectionError(t_est, t_gt):
    """
    Angular error between the estimated and ground-truth translation directions.
    From E only the direction of t can be recovered (its norm is arbitrary), so the
    error is measured as the angle between both vectors:
        theta = arccos( (t_est . t_gt) / (||t_est|| ||t_gt||) )
    No abs() is applied: the sign of t is fixed by the cheirality check, so a wrong
    sign must show up as an error close to 180 deg.
     -input:
         t_est: (3,) estimated translation (any norm).
         t_gt: (3,) ground-truth translation (any norm).
     -output:
         theta: direction error in degrees (0 = same direction, 180 = opposite).
    """
    cos_theta = np.dot(t_est, t_gt) / (np.linalg.norm(t_est) * np.linalg.norm(t_gt))
    # Clip: round-off can push the value slightly outside [-1, 1] -> arccos gives NaN
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def pointsError(X_est, X_gt):
    """
    Euclidean error between estimated and ground-truth 3D points.
    Both sets must be in the same frame and scale (e.g. after alignToWorld)
    and in the same order (column i of X_est corresponds to column i of X_gt).
        d_i = || X_est_i - X_gt_i ||
     -input:
         X_est: (3xN) estimated 3D points.
         X_gt: (3xN) ground-truth 3D points.
     -output:
         mean: mean of d_i (world units).
         median: median of d_i (robust to a few bad points).
         rmse: sqrt(mean(d_i^2)) (penalizes large errors more).
    """
    d = np.linalg.norm(X_est[:3, :] - X_gt[:3, :], axis=0)     # (N,) one distance per point
    return np.mean(d), np.median(d), np.sqrt(np.mean(d**2))


def reprojectionError(P, X, x):
    """
    Reprojection error of 3D points in one image (does not need ground truth).
    Each 3D point is projected with P and compared with the measured pixel:
        x_proj = P @ [X; 1]  ->  (u, v) = x_proj[:2] / x_proj[2]
        e_i = || x_i - (u_i, v_i) ||
     -input:
         P: (3x4) projection matrix of the camera (same frame as X).
         X: (3xN) 3D points.
         x: (2xN or 3xN) measured pixel points (only the first two rows are used).
     -output:
         rmse: sqrt(mean(e_i^2)) in pixels.
    """
    X_h = np.vstack((X[:3, :], np.ones((1, X.shape[1]))))
    x_proj = P @ X_h
    x_proj = x_proj[:2, :] / x_proj[2, :]                       # homogeneous -> pixels
    e = np.linalg.norm(x[:2, :] - x_proj, axis=0)               # (N,) one error per point
    return np.sqrt(np.mean(e**2))

#***********************************************************************
#+++Homography
#***********************************************************************

def plotTransferredPointsHomography(img1, img2, H_21,colors=('r', 'g', 'b', 'c', 'm', 'y')):
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.imshow(img1); ax1.set_title("Click points in image 1 (Enter to finish)")
    ax2.imshow(img2); ax2.set_title("Display the transferred point in image 2")

    points = []
    k = 0
    while True:
        plt.sca(ax1)
        pts = plt.ginput(1, timeout=0)
        if not pts:
            break
        u1, v1 = pts[0]
        c = colors[k % len(colors)]

        x1 = np.array([u1, v1, 1.0])
        
        x2 = H_21 @ x1

        x2 /= x2[2]

        u2, v2 = x2[0], x2[1] 

        ax1.plot(u1, v1, 'x', color=c, markersize=10)
        #plt.sca(ax2)
        ax2.plot(u2, v2, 'x', color=c, markersize=10)
        ax2.set_xlim(0, img2.shape[1]); ax2.set_ylim(img2.shape[0], 0)
        plt.draw()

        points.append(x2)
        k += 1
    plt.show(block=True)

    return np.array(points).T


def homographyFromGroundTruth(T_w_c1, T_w_c2, K_c1, K_c2, Pi_1):
    """
    Compute the homography H_21 induced by a plane, from the ground-truth poses.
    For points X on the plane Pi_1 (expressed in camera 1: n^T X + d = 0):
        x2 ~ H_21 @ x1,   H_21 = K_c2 @ (R_21 - t_21 @ n^T / d) @ K_c1^-1
    with (R_21, t_21) the relative pose that maps points from camera 1 to camera 2
    (T_21 = T_c2_c1 = inv(T_w_c2) @ T_w_c1).
     -input:
         T_w_c1: (4x4) pose of camera 1 in the world frame.
         T_w_c2: (4x4) pose of camera 2 in the world frame.
         K_c1: (3x3) intrinsic calibration matrix of camera 1.
         K_c2: (3x3) intrinsic calibration matrix of camera 2.
         Pi_1: (4,) plane [n, d] in camera 1 coordinates (n^T X + d = 0).
     -output:
         H_21: (3x3) homography (pixels image 1 -> pixels image 2), normalized so H_21[2,2] = 1.
    """
    # Plane: n^T X + d = 0
    n = Pi_1[0:3]
    d = Pi_1[3]

    # Relative pose: T_c2_w @ T_w_c1 = T_c2_c1 (maps points camera 1 -> camera 2)
    T_21 = np.linalg.inv(T_w_c2) @ T_w_c1
    R_21 = T_21[0:3, 0:3]
    t_21 = T_21[0:3, 3]

    # Homography induced by the plane
    H_21 = K_c2 @ (R_21 - np.outer(t_21, n) / d) @ np.linalg.inv(K_c1)

    # Normalize (H is defined up to scale)
    H_21 = H_21 / H_21[2, 2]
    return H_21


def toPixels(x):
    """
    Return the (2xN) pixel coordinates of 2xN points or 3xN homogeneous points.
    """
    return x[:2, :] / x[2, :] if x.shape[0] == 3 else x[:2, :]


def homographyFromMatches(x1, x2):
    """
    Estimate the homography H_21 (x2 ~ H_21 @ x1) with the linear DLT method.
    Each match gives two equations, linear in the 9 entries of H:
        [u1 v1 1  0  0  0  -u2*u1 -u2*v1 -u2] @ h = 0
        [0  0  0  u1 v1 1  -v2*u1 -v2*v1 -v2] @ h = 0
    Stacking N >= 4 matches gives A (2N x 9) @ h = 0, solved by SVD (last row of Vt).
    The points are normalized first (see normalizationMatrix).
     -input:
         x1: (2xN or 3xN) pixel points in image 1, N >= 4 (points on the plane).
         x2: (2xN or 3xN) corresponding pixel points in image 2.
     -output:
         H_21: (3x3) homography, normalized so H_21[2,2] = 1.
    """
    # 0. Hartley normalization of each image's points
    T1, T2 = normalizationMatrix(x1), normalizationMatrix(x2)
    p1 = T1 @ np.vstack((toPixels(x1), np.ones((1, x1.shape[1]))))
    p2 = T2 @ np.vstack((toPixels(x2), np.ones((1, x2.shape[1]))))
    u1, v1 = p1[0, :], p1[1, :]
    u2, v2 = p2[0, :], p2[1, :]

    ones = np.ones_like(u1)
    zeros = np.zeros_like(u1)

    # Two equations per match -> (N, 9) each
    A1 = np.stack([u1, v1, ones,
                   zeros, zeros, zeros,
                   -u2*u1, -u2*v1, -u2], axis=1)
    A2 = np.stack([zeros, zeros, zeros,
                   u1, v1, ones,
                   -v2*u1, -v2*v1, -v2], axis=1)
    A = np.vstack([A1, A2])                         # (2N, 9)

    # Solve A h = 0 -> last row of Vt (smallest singular value)
    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1, :].reshape(3, 3)

    # Undo the normalization: H = T2^-1 @ H_n @ T1
    H_21 = np.linalg.inv(T2) @ H_n @ T1

    # Normalize (H is defined up to scale)
    return H_21 / H_21[2, 2]


def homographyResiduals(H_21, x1, x2):
    """
    Transfer error of a homography for EACH match: points of image 1 are mapped
    to image 2 with H_21 and compared with the measured points in image 2.
        e_i = || x2_i - pixels(H_21 @ x1_i) ||
    One error per match is what RANSAC needs to classify each match as inlier
    (e_i < threshold) or outlier. If H_21 maps a point to infinity (third
    homogeneous coordinate = 0, possible for bad RANSAC hypotheses), its error
    is inf, so it is always an outlier.
     -input:
         H_21: (3x3) homography (image 1 -> image 2).
         x1: (2xN or 3xN) pixel points in image 1.
         x2: (2xN or 3xN) corresponding pixel points in image 2.
     -output:
         errors: (N,) e_i in pixels, one per match.
    """
    x1, x2 = toPixels(x1), toPixels(x2)
    x1_h = np.vstack((x1, np.ones((1, x1.shape[1]))))
    with np.errstate(divide='ignore', invalid='ignore'):   # point at infinity -> inf/nan
        x2_pred = toPixels(H_21 @ x1_h)
        errors = np.linalg.norm(x2 - x2_pred, axis=0)      # (N,) one error per point
    return np.nan_to_num(errors, nan=np.inf, posinf=np.inf)


def homographyTransferError(H_21, x1, x2):
    """
    Transfer error of a homography: points of image 1 are mapped to image 2 with
    H_21 and compared with the measured points in image 2.
        e_i = || x2_i - pixels(H_21 @ x1_i) ||   (see homographyResiduals)
     -input:
         H_21: (3x3) homography (image 1 -> image 2).
         x1: (2xN or 3xN) pixel points in image 1.
         x2: (2xN or 3xN) corresponding pixel points in image 2.
     -output:
         rmse: sqrt(mean(e_i^2)) in pixels.
    """
    errors = homographyResiduals(H_21, x1, x2)
    return np.sqrt(np.mean(errors**2))




#########################################################################


#########################################################################
#--Lab 03--
#########################################################################
#***********************************************************************
#+++RANSAC (generic, used for the homography and the fundamental matrix)
#***********************************************************************
def nRansacAttempts(inlierFrac, pMinSet, P=0.999):
    """
    Number of random samples so that, with probability P, at least one minimal
    sample is free of outliers:  m = log(1 - P) / log(1 - w^s)
     -input:
         inlierFrac: w, fraction of inliers (0..1).
         pMinSet: s, size of the minimal sample (4 for H, 8 for F).
         P: desired probability of drawing at least one sample without outliers.
     -output:
         m: number of attempts (a huge number if w^s ~ 0, to be capped by the caller).
    """
    pGood = np.clip(inlierFrac, 0.0, 1.0)**pMinSet   # P(sample without outliers)
    if pGood <= 1e-12:
        return np.iinfo(np.int32).max                 # caller caps it with maxAttempts
    if pGood >= 1.0:
        return 1
    return int(np.ceil(np.log(1 - P) / np.log1p(-pGood)))


def ransac(x1, x2, pMinSet, fitModel, residuals, threshold, P=0.999,
           maxAttempts=20000, seed=0, nStore=0):
    """
    Generic RANSAC for two-view models (homography, fundamental matrix).
    Each iteration: random minimal sample -> model hypothesis -> votes = number of
    matches whose residual is below the threshold. The most voted hypothesis wins.
    The number of attempts is updated adaptively with the best inlier ratio found.
    The model is given as two functions, so the same loop serves for H and F:
        H: ransac(x1, x2, 4, homographyFromMatches, homographyResiduals, thr)
        F: ransac(x1, x2, 8, fundamentalFromEightPoints, fundamentalResiduals, thr)
     -input:
         x1, x2: (3xN) homogeneous matched points.
         pMinSet: size of the minimal sample (4 for H, 8 for F).
         fitModel: f(x1, x2) -> model (3x3) or None.
         residuals: f(model, x1, x2) -> (N,) error in pixels.
         threshold: inlier threshold in pixels.
         P: desired probability of drawing at least one sample without outliers.
         maxAttempts: maximum number of attempts.
         seed: random seed (reproducible results).
         nStore: if > 0, keep the hypotheses that improved the best vote count
                 (sample, inliers) and return nStore of them (first, ..., last) for plotting.
     -output:
         model: most voted model.
         inliers: (N,) boolean mask.
         history: list of dicts {'sample', 'inliers', 'nVotes', 'iteration'}.
    """

    """
    Step 1 — Random sampling

    Randomly select pMinSet correspondences from your matches (4 for H, 8 for F).

    Step 2 — Model estimation

    Compute a candidate model (H or F) using those correspondences.


    Step 3 — Evaluate all matches

    Measure the error of every match with respect to the model. For H: transfer each
    point from image 1 to image 2 and measure its distance to the corresponding observed
    point. For F: distance of each point to its epipolar line.


    Step 4 — Count inliers

    Count how many matches have an error below the chosen threshold. These are the votes for that hypothesis.

    Step 5 — Repeat and select

    Repeat with new random samples, retaining the model with the largest inlier count.
    """

    N = x1.shape[1]
    if N < pMinSet:
        raise ValueError(f'RANSAC needs at least {pMinSet} matches, got {N}')

    rng = np.random.default_rng(seed)
    nAttempts = maxAttempts
    bestVotes, bestModel, bestInliers = -1, None, np.zeros(N, bool)
    history = []

    k = 0
    while k < nAttempts:
        # 1. RANDOM SAMPLE: pick s different matches at random
        sample = rng.choice(N, size=pMinSet, replace=False)
        # 2. HYPOTHESIS: fit a model to ONLY those s matches
        model = fitModel(x1[:, sample], x2[:, sample])
        k += 1
        if model is None:   # degenerate sample
            continue
        # 3. EVALUATE: measure how well EVERY match fits this model
        inliers = residuals(model, x1, x2) < threshold # one error per match # True/False per match 
        # 4. VOTE: count the matches that agree
        nVotes = int(np.sum(inliers))                  
        # 5. KEEP THE BEST
        if nVotes > bestVotes:
            if nStore > 0:
                history.append({'sample': sample, 'inliers': inliers,
                                'nVotes': nVotes, 'iteration': k})
            bestVotes, bestModel, bestInliers = nVotes, model, inliers
            # 6. ADAPT: with a better inlier estimate, we may need fewer iterations
            # w <- votes / N                                  # estimated inlier ratio
            # m <- log(1 - P) / log(1 - w^s)                  # iterations needed
            # maxIterations <- min(20000, m)  
            #           
            # Adaptive number of attempts with the current inlier ratio
            nAttempts = min(maxAttempts, nRansacAttempts(nVotes / N, pMinSet, P))

    if len(history) > nStore:   # evenly spaced improvements, always first and last
        history = [history[i] for i in np.linspace(0, len(history) - 1, nStore).astype(int)]
    print(f'  RANSAC: {k} attempts, {bestVotes}/{N} inliers ({100 * bestVotes / N:.1f} %)')
    return bestModel, bestInliers, history
    #The idea in one sentence:
    #Guess from a few random matches, check the guess against all of them, repeat, 
    # and keep the guess most matches agree with. Outliers can't spoil the result, 
    # because a guess built from an outlier simply gets few votes.


#***********************************************************************
#+++Fundamental matrix residuals
#***********************************************************************
def pointLineDistance(l, x):
    """
    Distance from points to lines, column by column:
        d_i = |l_i . x_i| / sqrt(a_i^2 + b_i^2),   l_i = (a_i, b_i, c_i)
     -input:
         l: (3xN) lines in homogeneous coordinates.
         x: (3xN) homogeneous points.
     -output:
         d: (N,) distances in pixels (inf for a degenerate line a = b = 0).
    """
    num = np.abs(np.sum(l * (x / x[2]), axis=0))
    with np.errstate(divide='ignore', invalid='ignore'):
        d = num / np.sqrt(l[0]**2 + l[1]**2)
    return np.nan_to_num(d, nan=np.inf, posinf=np.inf)


def fundamentalResiduals(F_21, x1, x2):
    """
    Symmetric epipolar distance for EACH match: mean of
        d(x2, F_21 x1)     distance of x2 to its epipolar line in image 2
        d(x1, F_21^T x2)   distance of x1 to its epipolar line in image 1
    One error per match, so RANSAC can classify each match as inlier or outlier.
     -input:
         F_21: (3x3) fundamental matrix (x2^T @ F_21 @ x1 = 0).
         x1: (3xN) homogeneous pixel points in image 1.
         x2: (3xN) corresponding homogeneous pixel points in image 2.
     -output:
         errors: (N,) symmetric epipolar distance in pixels.
    """
    return 0.5 * (pointLineDistance(F_21 @ x1, x2) + pointLineDistance(F_21.T @ x2, x1))


#***********************************************************************
#+++Plane from homography
#***********************************************************************
def planeFromHomography(H_21, K1, K2, T_w_c1, T_w_c2):
    """
    Recover the scene plane that induces H_21, using the ground-truth relative pose.
        K2^-1 H_21 K1 = lambda * (R_21 - t_21 n^T / d)
    Linear in lambda and v = lambda * n / d  (9 equations, 4 unknowns -> least squares).
     -input:
         H_21: (3x3) homography (image 1 -> image 2).
         K1, K2: (3x3) intrinsic calibration matrices of cameras 1 and 2.
         T_w_c1, T_w_c2: (4x4) ground-truth poses of the cameras in the world frame.
     -output:
         n_c1: (3,) unit normal of the plane in camera 1 (pointing towards camera 1).
         d: distance (m) from camera 1 to the plane.
         n_w: (3,) normal in the world frame.
    """
    T_21 = np.linalg.inv(T_w_c2) @ T_w_c1
    R, t = T_21[:3, :3], T_21[:3, 3]
    A = np.linalg.inv(K2) @ H_21 @ K1
    # vec(A) = lambda * vec(R) - vec(t v^T)  -> unknowns [lambda, v1, v2, v3]
    M = np.zeros((9, 4))
    M[:, 0] = R.reshape(-1)
    for j in range(3):
        E = np.zeros((3, 3)); E[:, j] = -t
        M[:, 1 + j] = E.reshape(-1)
    sol, *_ = np.linalg.lstsq(M, A.reshape(-1), rcond=None)
    lam, v = sol[0], sol[1:]
    m = v / lam                                   # n / d
    d = 1.0 / np.linalg.norm(m)
    n_c1 = m * d
    if n_c1[2] > 0:                               # normal pointing towards camera 1
        n_c1 = -n_c1
    n_w = T_w_c1[:3, :3] @ n_c1
    return n_c1, d, n_w

#***********************************************************************
#+++Homography RANSAC
#   (ransac + homographyFromMatches + homographyResiduals)
#***********************************************************************
def ransacHomography(x1, x2, threshold=2.0, nStore=0, seed=0):
    """
    RANSAC with the 4-point minimal solution, then least-squares refit of H with all
    inliers (and inliers recomputed with the refined H).
    """
    H, inliers, history = ransac(x1, x2, 4, homographyFromMatches, homographyResiduals,
                                 threshold, nStore=nStore, seed=seed)
    H_ls = homographyFromMatches(x1[:, inliers], x2[:, inliers])
    inliers_ls = homographyResiduals(H_ls, x1, x2) < threshold
    print(f'  After LS refinement: {np.sum(inliers_ls)} inliers')
    return H_ls, inliers_ls, history


#***********************************************************************
#+++Fundamental matrix RANSAC
#   (ransac + fundamentalFromEightPoints + fundamentalResiduals)
#***********************************************************************
def ransacFundamental(x1, x2, threshold=2.0, nStore=0, seed=0):
    """RANSAC with the 8-point solution + least-squares refit with all inliers."""
    F, inliers, history = ransac(x1, x2, 8, fundamentalFromEightPoints,
                                 fundamentalResiduals, threshold, nStore=nStore, seed=seed)
    F_ls = fundamentalFromEightPoints(x1[:, inliers], x2[:, inliers])
    inliers_ls = fundamentalResiduals(F_ls, x1, x2) < threshold
    print(f'  After LS refinement: {np.sum(inliers_ls)} inliers')
    return F_ls, inliers_ls, history


#***********************************************************************
#+++Ground truth (to check an estimated F)
#   (epipoles of an estimated F: computeEpipoles)
#***********************************************************************
def fundamentalFromGroundTruth(T_w_c1, T_w_c2, K1, K2):
    """
    Ground-truth fundamental matrix: F_21 = K2^-T [t_21]x R_21 K1^-1.
     -input:
         T_w_c1, T_w_c2: (4x4) ground-truth poses of the cameras in the world frame.
         K1, K2: (3x3) intrinsic calibration matrices.
     -output:
         F_21: (3x3) fundamental matrix, unit Frobenius norm.
    """
    return fundamentalMatrixFromEssential(essentialFromGroundTruth(T_w_c1, T_w_c2), K1, K2)


def epipolesFromGroundTruth(T_w_c1, T_w_c2, K1, K2):
    """
    Ground-truth epipoles, by projecting each optical centre into the other image:
        e1 = projection of the optical centre of camera 2 in image 1
        e2 = projection of the optical centre of camera 1 in image 2
    The optical centre of a camera in the world is the last column of T_w_c.
     -input:
         T_w_c1, T_w_c2: (4x4) ground-truth poses of the cameras in the world frame.
         K1, K2: (3x3) intrinsic calibration matrices.
     -output:
         e1, e2: (3,) epipoles in homogeneous pixel coordinates (e[2] = 1).
    """
    P1 = computeProjectionMatrix(K1, invert_transform(T_w_c1))   # world -> image 1
    P2 = computeProjectionMatrix(K2, invert_transform(T_w_c2))   # world -> image 2
    e1 = projectPoints(P1, T_w_c2[:, 3:4])                       # centre of camera 2
    e2 = projectPoints(P2, T_w_c1[:, 3:4])                       # centre of camera 1
    return np.append(e1[:, 0], 1.0), np.append(e2[:, 0], 1.0)



#########################################################################



#########################################################################
#--Lab 04--
#########################################################################
# ############################################################################
# FUNCTIONS FOR ROTATION PARAMETERIZATION Apendix A
# ############################################################################

def crossMatrix(x):
    """
    Create the skew-symmetric (cross-product) matrix from a 3D vector.
    
    -input:
      x: 3D vector [x1, x2, x3]
    -output:
      M: 3x3 skew-symmetric matrix such that M @ v = x × v
    """
    M = np.array([[0, -x[2], x[1]],
                  [x[2], 0, -x[0]],
                  [-x[1], x[0], 0]], dtype=float)
    return M

def crossMatrixInv(M):
    """
    Extract the vector from a skew-symmetric matrix.
    
    -input:
      M: 3x3 skew-symmetric matrix
    -output:
      x: 3D vector [x1, x2, x3]
    """
    x = np.array([M[2, 1], M[0, 2], M[1, 0]])
    return x

def rotationMatrixToTheta(R):
    """
    Convert rotation matrix to so(3) parameterization (3 parameters).
    Uses logarithmic mapping: theta = log(R)
    
    -input:
      R: 3x3 rotation matrix
    -output:
      theta: 3-parameter vector in so(3)
    """
    # IMPORTANT: Cast to float64 to avoid numerical issues
    R = R.astype('float64')
    
    # Logarithmic mapping
    logR = scAlg.logm(R)
    
    # Extract the vector from the skew-symmetric matrix
    theta = crossMatrixInv(logR.real)  # .real to remove tiny imaginary parts
    
    return theta

def thetaToRotationMatrix(theta):
    """
    Convert so(3) parameterization to rotation matrix.
    Uses exponential mapping: R = exp([theta]_x)
    
    -input:
      theta: 3-parameter vector in so(3)
    -output:
      R: 3x3 rotation matrix
    """
    # Create skew-symmetric matrix
    theta_cross = crossMatrix(theta)
    
    # Exponential mapping
    R = scAlg.expm(theta_cross)
    
    return R

def unitVectorFromAngles(theta):
    """
    Get a unit vector from two angles (azimuth and elevation).
    -input:
        theta: (2x1) angles [azimuth; elevation]
    -output:
        u: (3x1) unit vector
    """ 
    azimuth = theta[0]
    elevation = theta[1]
    u = np.array([[np.cos(elevation) * np.cos(azimuth)],
                  [np.cos(elevation) * np.sin(azimuth)],
                  [np.sin(elevation)]])
    return u / np.linalg.norm(u)

def anglesFromUnitVector(t):
    """
    Get the two angles (azimuth, elevation) of a direction vector.
    Inverse of unitVectorFromAngles.
    -input:
        t: (3,) or (3x1) vector (any norm)
    -output:
        angles: (2,) [azimuth, elevation]
    """
    t = np.asarray(t, dtype=float).flatten()
    t = t / np.linalg.norm(t)
    azimuth = np.arctan2(t[1], t[0])
    elevation = np.arcsin(np.clip(t[2], -1.0, 1.0))
    return np.array([azimuth, elevation])


def resBundleProjection(Op, x1Data, x2Data, K_c, nPoints):
    """
    Residual function for bundle adjustment from two views.
    
    -input:
      Op: Optimization parameters vector
          - Op[0:3]: theta (so(3) parameterization of R_21)
          - Op[3:6]: t (translation of camera 2 w.r.t. camera 1)
          - Op[6:]: X1 (3D points in camera 1 frame, flattened as [X1, Y1, Z1, X2, Y2, Z2, ...])
      x1Data: (3xnPoints) 2D points in image 1 (homogeneous coordinates)
      x2Data: (3xnPoints) 2D points in image 2 (homogeneous coordinates)
      K_c: (3x3) Intrinsic calibration matrix
      nPoints: Number of points
      
    -output:
      res: residuals vector (4*nPoints,)
           For each point: [res_x1, res_y1, res_x2, res_y2]
    """
    
    # ########################################
    # 1. EXTRACT PARAMETERS FROM Op
    # ########################################
    
    # Extract rotation (so(3) parameterization)
    theta = Op[0:3]
    R_21 = thetaToRotationMatrix(theta)
    
    # Extract translation
    t_21 = Op[3:6].reshape(3, 1)
    
    # Extract 3D points (reshape from flat array to 3xN)
    X1 = Op[6:].reshape(3, nPoints)
    
    # ########################################
    # 2. PROJECT 3D POINTS TO BOTH CAMERAS
    # ########################################
    
    # Camera 1: at origin [I | 0]
    X1_homogeneous = np.vstack((X1, np.ones((1, nPoints))))  # 4xN
    x1_projected = K_c @ np.eye(3, 4) @ X1_homogeneous  # 3xN
    
    # Normalize to get pixel coordinates
    x1_projected = x1_projected / x1_projected[2, :]  # Divide by Z
    
    # Camera 2: at pose [R_21 | t_21]
    T_21 = np.hstack((R_21, t_21))  # 3x4
    x2_projected = K_c @ T_21 @ X1_homogeneous  # 3xN
    
    # Normalize to get pixel coordinates
    x2_projected = x2_projected / x2_projected[2, :]
    
    # ########################################
    # 3. COMPUTE RESIDUALS
    # ########################################
    
    # Residuals in image 1 (only x, y components)
    res_x1 = x1Data[0, :] - x1_projected[0, :]  # Nx1
    res_y1 = x1Data[1, :] - x1_projected[1, :]  # Nx1
    
    # Residuals in image 2 (only x, y components)
    res_x2 = x2Data[0, :] - x2_projected[0, :]  # Nx1
    res_y2 = x2Data[1, :] - x2_projected[1, :]  # Nx1
    
    # Stack all residuals into a single vector
    # Order: [res_x1[0], res_y1[0], res_x2[0], res_y2[0], res_x1[1], res_y1[1], ...]
    res = np.empty(4 * nPoints)
    for i in range(nPoints):
        res[4*i]     = res_x1[i]
        res[4*i + 1] = res_y1[i]
        res[4*i + 2] = res_x2[i]
        res[4*i + 3] = res_y2[i]
    
    return res

# ########################################
# BUNDLE ADJUSTMENT OPTIMIZATION
# ########################################

def bundleAdjustment(x1Data, x2Data, K_c, T_21_init, X1_init, normal_t12):
    """
    Perform bundle adjustment optimization.
    
    -input:
      x1Data: (3xN) 2D points in image 1 (homogeneous)
      x2Data: (3xN) 2D points in image 2 (homogeneous)
      K_c: (3x3) Camera calibration matrix
      T_21_init: (4x4) Initial pose of camera 2 w.r.t. camera 1
      X1_init: (3xN) Initial 3D points in camera 1 frame
      
    -output:
      T_21_opt: (4x4) Optimized pose
      X1_opt: (3xN) Optimized 3D points
      res_initial: Initial residuals
      res_final: Final residuals
    """
    
    nPoints = x1Data.shape[1]
    
    # ########################################
    # 1. PREPARE INITIAL PARAMETERS
    # ########################################
    
    # Extract R and t from initial pose
    R_21_init = T_21_init[:3, :3]
    t_21_init = T_21_init[:3, 3]
    
    # Convert rotation to so(3) parameterization
    theta_init = rotationMatrixToTheta(R_21_init)
    
    # Flatten 3D points
    X1_flat = X1_init.flatten()  # [X1, Y1, Z1, X2, Y2, Z2, ...]
    
    # Concatenate all parameters
    Op_init = np.hstack((theta_init, t_21_init, X1_flat))
    
    print(f"Initial parameters: {len(Op_init)} values")
    print(f"  - Rotation (theta): 3 parameters")
    print(f"  - Translation: 3 parameters")
    print(f"  - 3D points: {3 * nPoints} parameters")
    print()
    
    # ########################################
    # 2. COMPUTE INITIAL RESIDUALS
    # ########################################
    
    res_initial = resBundleProjection(Op_init, x1Data, x2Data, K_c, nPoints)
    cost_initial = np.sum(res_initial**2)
    
    print("=== INITIAL STATE ===")
    print(f"Initial cost (sum of squared residuals): {cost_initial:.4f}")
    print(f"RMS reprojection error: {np.sqrt(cost_initial / (4 * nPoints)):.4f} pixels")
    print()
    
    # ########################################
    # 3. RUN OPTIMIZATION
    # ########################################
    
    print("Running bundle adjustment optimization...")
    print("This may take a few seconds...")
    print()
    
    result = scOptim.least_squares(
        resBundleProjection,
        Op_init,
        args=(x1Data, x2Data, K_c, nPoints),
        method='lm',  # Levenberg-Marquardt
        verbose=2      # Show optimization progress
    )
    
    Op_opt = result.x
    res_final = result.fun
    cost_final = result.cost


   ######################################################################
    print()
    print("=== OPTIMIZATION RESULT ===")
    print(f"Final cost: {cost_final:.4f}")
    print(f"RMS reprojection error: {np.sqrt(2 * cost_final / (4 * nPoints)):.4f} pixels")
    print(f"Optimization success: {result.success}")
    print(f"Number of iterations: {result.nfev}")
    print()
    
    # ########################################
    # 4. EXTRACT OPTIMIZED PARAMETERS
    # ########################################
    
    theta_opt = Op_opt[0:3]
    t_21_opt = Op_opt[3:6]
    X1_opt = Op_opt[6:].reshape(3, nPoints)    
    R_21_opt = thetaToRotationMatrix(theta_opt)

    #Scaling to GT in meters
    ###############################################################
    norm_t_opt = np.linalg.norm(t_21_opt)     # the actual optimized translation
    if norm_t_opt > 1e-8:
        scale2 = normal_t12 / norm_t_opt
    else:
        scale2 = 1.0
        print("Warning: t_opt norm ~0, do not scale.") 
    ###
    # scaled parameters points and translation
    t_21_opt = t_21_opt * scale2
    X1_opt = X1_opt * scale2 
    #Poses scaled
    ################################################################
    
    T_21_opt = np.eye(4)
    T_21_opt[:3, :3] = R_21_opt
    T_21_opt[:3, 3] = t_21_opt
    
    return T_21_opt, X1_opt, res_initial, res_final



#########################################################################


#########################################################################
#--Lab 05--
#########################################################################
def kannalaBrandtProjection(X: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Project 3D points (camera frame) with the Kannala-Brandt fisheye model.

        phi   = atan2(y, x)
        theta = atan2(sqrt(x^2 + y^2), z)
        d     = theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9
        u     = K [d cos(phi), d sin(phi), 1]^T

    Args:
        X: 3xN or 4xN (homogeneous) points in camera coordinates.
        K: 3x3 intrinsic matrix.
        D: distortion coefficients, [k1, k2, k3, k4] = D[0:4].

    Returns:
        u: 3xN homogeneous pixel coordinates (last row = 1).
    """
    X = np.asarray(X, dtype=float).reshape(X.shape[0], -1)
    if X.shape[0] == 4:
        X = X[:3, :] / X[3, :]           # dehomogenize
    k1, k2, k3, k4 = np.asarray(D, dtype=float).ravel()[:4]

    x, y, z = X[0, :], X[1, :], X[2, :]
    phi = np.arctan2(y, x)
    theta = np.arctan2(np.sqrt(x**2 + y**2), z)
    d = theta + k1*theta**3 + k2*theta**5 + k3*theta**7 + k4*theta**9

    xc = np.vstack((d * np.cos(phi), d * np.sin(phi), np.ones_like(d)))
    u = K @ xc
    return u


def kannalaBrandtUnprojection(u: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Unproject pixels to unit rays (camera frame) with the Kannala-Brandt model.

        [xc, yc, 1]^T = K^-1 u
        d   = sqrt(xc^2 + yc^2),  phi = atan2(yc, xc)
        theta: real positive root of k4 t^9 + k3 t^7 + k2 t^5 + k1 t^3 + t - d = 0
        v   = [sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)]^T

    Args:
        u: 2xN or 3xN (homogeneous) pixel coordinates.
        K: 3x3 intrinsic matrix.
        D: distortion coefficients, [k1, k2, k3, k4] = D[0:4].

    Returns:
        v: 3xN unit direction vectors in camera coordinates.
    """
    u = np.asarray(u, dtype=float).reshape(u.shape[0], -1)
    if u.shape[0] == 2:
        u = np.vstack((u, np.ones((1, u.shape[1]))))
    k1, k2, k3, k4 = np.asarray(D, dtype=float).ravel()[:4]

    xc = np.linalg.inv(K) @ (u / u[2, :])
    d = np.sqrt(xc[0, :]**2 + xc[1, :]**2)
    phi = np.arctan2(xc[1, :], xc[0, :])

    theta = np.zeros_like(d)
    for i in range(d.size):
        # polynomial coefficients from theta^9 down to theta^0
        coeffs = [k4, 0, k3, 0, k2, 0, k1, 0, 1, -d[i]]
        roots = np.roots(coeffs)
        real = roots[np.abs(roots.imag) < 1e-8].real
        real = real[real >= 0]
        # several real roots may exist: the physical one is closest to d (theta ~ d)
        theta[i] = real[np.argmin(np.abs(real - d[i]))] if real.size else d[i]

    v = np.vstack((np.sin(theta) * np.cos(phi),
                   np.sin(theta) * np.sin(phi),
                   np.cos(theta)))
    return v


def planesFromRay(v: np.ndarray):
    """
    Two orthogonal planes through the camera center that contain each ray.

        Pi_sym  = [-vy,     vx,     0,           0]^T
        Pi_perp = [-vz*vx, -vz*vy,  vx^2 + vy^2, 0]^T

    Their intersection is the ray itself.

    Args:
        v: 3xN ray directions in camera coordinates.

    Returns:
        Pi_sym, Pi_perp: 4xN planes (one column per ray) in camera coordinates.
    """
    v = np.asarray(v, dtype=float).reshape(3, -1)
    vx, vy, vz = v[0, :], v[1, :], v[2, :]
    zeros = np.zeros_like(vx)
    Pi_sym = np.vstack((-vy, vx, zeros, zeros))
    Pi_perp = np.vstack((-vz * vx, -vz * vy, vx**2 + vy**2, zeros))
    return Pi_sym, Pi_perp


def triangulateRaysPlanes(v1: np.ndarray, v2: np.ndarray,
                          T_wc1: np.ndarray, T_wc2: np.ndarray) -> np.ndarray:
    """
    Triangulate 3D points from two calibrated rays using planes.

    Each ray gives two planes (planesFromRay) in its camera frame. They are
    transferred to W with Pi_w = T_cw^T Pi_c, stacked into a 4x4 matrix A and
    the point is the solution of A X_w = 0 (last right singular vector).

    Args:
        v1, v2: 3xN rays in camera 1 and camera 2 coordinates.
        T_wc1, T_wc2: 4x4 poses of camera 1 and 2 with respect to W.

    Returns:
        X_w: 4xN homogeneous 3D points in W (last row = 1).
    """
    T_c1w = invert_transform(T_wc1)
    T_c2w = invert_transform(T_wc2)

    Pi1_sym, Pi1_perp = planesFromRay(v1)
    Pi2_sym, Pi2_perp = planesFromRay(v2)

    # planes expressed in W
    Pi1_sym, Pi1_perp = T_c1w.T @ Pi1_sym, T_c1w.T @ Pi1_perp
    Pi2_sym, Pi2_perp = T_c2w.T @ Pi2_sym, T_c2w.T @ Pi2_perp

    nPoints = Pi1_sym.shape[1]
    X_w = np.zeros((4, nPoints))
    for i in range(nPoints):
        A = np.vstack((Pi1_sym[:, i], Pi1_perp[:, i],
                       Pi2_sym[:, i], Pi2_perp[:, i]))
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1, :]
        X_w[:, i] = X / X[3]
    return X_w


def kannalaBrandtReprojectionError(K: np.ndarray, D: np.ndarray, T_wc: np.ndarray,
                                   X_w: np.ndarray, x: np.ndarray):
    """
    Reprojection error of 3D points in a Kannala-Brandt camera.

    Args:
        K, D: intrinsics and distortion coefficients of the camera.
        T_wc: 4x4 pose of the camera with respect to W.
        X_w: 4xN homogeneous 3D points in W.
        x: 2xN or 3xN observed pixels.

    Returns:
        err: N array with the euclidean error of each point in pixels.
        x_proj: 3xN projected pixels.
    """
    X_c = invert_transform(T_wc) @ X_w
    x_proj = kannalaBrandtProjection(X_c, K, D)
    err = np.linalg.norm(x_proj[:2, :] - x[:2, :], axis=0)
    return err, x_proj


def resBundleFisheyeStereo(Op, x1Data, x2Data, x3Data, x4Data,
                           K_1, D1, K_2, D2, T_wc1, T_wc2, nPoints):
    """
    Residual function for bundle adjustment with a calibrated fisheye stereo
    rig observed in two poses (A and B) -> 4 Kannala-Brandt cameras.

    -input:
      Op: Optimization parameters vector
          - Op[0:3]: theta (so(3) parameterization of R_wAwB)
          - Op[3:6]: t_wAwB (translation of W_B w.r.t. W_A, metric)
          - Op[6:]:  X (3D points in W_A, flattened as [X..., Y..., Z...])
      x1Data, x2Data: (3xN) points of camera 1 and 2 in pose A
      x3Data, x4Data: (3xN) points of camera 1 and 2 in pose B
      K_1, D1, K_2, D2: intrinsics and Kannala-Brandt coefficients
      T_wc1, T_wc2: (4x4) extrinsics of the stereo rig (fixed)
      nPoints: Number of points

    -output:
      res: residuals vector (8*nPoints,)
           For each point: [x1, y1, x2, y2, x3, y3, x4, y4] residuals
    """
    # ########################################
    # 1. EXTRACT PARAMETERS FROM Op
    # ########################################
    T_wAwB = assemble_transform(thetaToRotationMatrix(Op[0:3]), Op[3:6])
    T_wBwA = invert_transform(T_wAwB)
    X = np.vstack((Op[6:].reshape(3, nPoints), np.ones((1, nPoints))))  # 4xN in W_A

    T_c1w = invert_transform(T_wc1)
    T_c2w = invert_transform(T_wc2)

    # ########################################
    # 2. PROJECT 3D POINTS TO THE 4 CAMERAS
    # ########################################
    x1_proj = kannalaBrandtProjection(T_c1w @ X, K_1, D1)
    x2_proj = kannalaBrandtProjection(T_c2w @ X, K_2, D2)
    x3_proj = kannalaBrandtProjection(T_c1w @ T_wBwA @ X, K_1, D1)
    x4_proj = kannalaBrandtProjection(T_c2w @ T_wBwA @ X, K_2, D2)

    # ########################################
    # 3. COMPUTE RESIDUALS
    # ########################################
    res = np.vstack((x1Data[:2, :] - x1_proj[:2, :],
                     x2Data[:2, :] - x2_proj[:2, :],
                     x3Data[:2, :] - x3_proj[:2, :],
                     x4Data[:2, :] - x4_proj[:2, :]))   # 8xN
    return res.T.flatten()                               # point by point


def bundleAdjustmentFisheyeStereo(x1Data, x2Data, x3Data, x4Data,
                                  K_1, D1, K_2, D2, T_wc1, T_wc2,
                                  T_wAwB_init, X_init):
    """
    Bundle adjustment of the rig pose T_wAwB and the 3D points (4 fisheye cameras).
    The scale is fixed by the calibrated stereo baseline, so t_wAwB is metric
    and no normalization/rescaling is needed (unlike the monocular lab 4 BA).

    -input:
      x1Data..x4Data: (3xN) observed points (cam1 A, cam2 A, cam1 B, cam2 B)
      K_1, D1, K_2, D2: intrinsics and Kannala-Brandt coefficients
      T_wc1, T_wc2: (4x4) extrinsics of the stereo rig
      T_wAwB_init: (4x4) seed of the pose of W_B w.r.t. W_A
      X_init: (3xN) or (4xN) initial 3D points in W_A

    -output:
      T_wAwB_opt: (4x4) optimized pose
      X_opt: (4xN) optimized 3D points in W_A
      res_initial: Initial residuals
      res_final: Final residuals
    """
    nPoints = x1Data.shape[1]

    # ########################################
    # 1. PREPARE INITIAL PARAMETERS
    # ########################################
    theta_init = rotationMatrixToTheta(T_wAwB_init[:3, :3])
    t_init = T_wAwB_init[:3, 3]
    Op_init = np.hstack((theta_init, t_init, X_init[:3, :].flatten()))

    print(f"Initial parameters: {len(Op_init)} values")
    print(f"  - Rotation (theta): 3 parameters")
    print(f"  - Translation: 3 parameters")
    print(f"  - 3D points: {3 * nPoints} parameters")
    print(f"Residuals: {8 * nPoints} values (4 cameras x 2 coordinates x {nPoints} points)")
    print()

    args = (x1Data, x2Data, x3Data, x4Data, K_1, D1, K_2, D2, T_wc1, T_wc2, nPoints)

    # ########################################
    # 2. OPTIMIZATION
    # ########################################
    res_initial = resBundleFisheyeStereo(Op_init, *args)
    result = scOptim.least_squares(resBundleFisheyeStereo, Op_init, args=args, method='lm')
    res_final = result.fun
    print(f"Optimization: {result.message} (nfev = {result.nfev})")

    # ########################################
    # 3. EXTRACT OPTIMIZED PARAMETERS
    # ########################################
    Op_opt = result.x
    T_wAwB_opt = assemble_transform(thetaToRotationMatrix(Op_opt[0:3]), Op_opt[3:6])
    X_opt = np.vstack((Op_opt[6:].reshape(3, nPoints), np.ones((1, nPoints))))

    return T_wAwB_opt, X_opt, res_initial, res_final



#########################################################################

if __name__ == '__main__':
    print("Testing Library")