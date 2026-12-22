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


#########################################################################
#--Feature tracks (step 5)
#########################################################################
def buildTracks(pairInliers, nImages):
    """
    Feature tracks from the verified pairwise matches: connected components of the
    match graph, computed with union-find. NEW (no lab equivalent: the labs
    worked with given correspondences).
    Each node is (image, keypoint index); each inlier match joins two nodes.
    If 8:120 <-> 9:455 and 9:455 <-> 15:37, then {8:120, 9:455, 15:37} is ONE track,
    i.e. one physical 3D point seen in images 8, 9 and 15.
    A component with two different keypoints of the same image is inconsistent
    (some wrong match survived RANSAC): the whole track is dropped.
     -input:
         pairInliers: dict (i, j) -> (Kx2) inlier keypoint indices [idx_i, idx_j].
         nImages: total number of images (columns of the output).
     -output:
         tracks: (nTracks x nImages) int, keypoint index of the track in each image,
                 -1 if the track is not seen there. Sorted by length (longest first).
         nConflicts: number of inconsistent components dropped.
         nObsConflicts: number of observations lost in them.
    """
    parent = {}

    def find(a):                                  # root of node a (with path halving)
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (i, j), idx in pairInliers.items():       # union of every inlier match
        for ki, kj in idx:
            ri, rj = find((i, int(ki))), find((j, int(kj)))
            if ri != rj:
                parent[ri] = rj

    components = {}
    for node in list(parent):
        components.setdefault(find(node), []).append(node)

    tracks, nConflicts, nObsConflicts = [], 0, 0
    for nodes in components.values():
        imgs = [i for i, _ in nodes]
        if len(set(imgs)) < len(imgs):            # two keypoints of the same image
            nConflicts += 1
            nObsConflicts += len(nodes)
            continue
        t = -np.ones(nImages, int)
        for i, k in nodes:
            t[i] = k
        tracks.append(t)

    tracks = np.array(tracks, int).reshape(-1, nImages)
    order = np.argsort(-(tracks >= 0).sum(axis=1), kind='stable')
    return tracks[order], nConflicts, nObsConflicts


#########################################################################
#--Relative pose and two-view triangulation with rays (step 6)
#########################################################################
def recoverPoseFromRays(E_21, v1, v2):
    """
    Relative pose from E with rays (adapts Lab 3 recoverPoseFromEssential).
    The four candidates of cvl.decomposeEssential are tested; for each one the
    rays are triangulated with Lab 5 cvl.triangulateRaysPlanes (camera 1 = reference)
    and a point counts as "in front" if it lies on the FORWARD half of its ray in
    both cameras: dot(X_c1, v1) > 0 and dot(X_c2, v2) > 0.
    (The lab test Z > 0 is not valid for fisheye: a ray at ~90 deg has Z ~ 0
    even when the point is in front.) The candidate with most votes wins.
     -input:
         E_21: (3x3) essential matrix (v2^T E_21 v1 = 0).
         v1, v2: (3xN) unit rays of the inlier matches.
     -output:
         T_21: (4x4) T_c2_c1 of the chosen candidate, ||t|| = 1.
         X_c1: (4xN) triangulated points in camera 1 (homogeneous).
         inFront: (N,) bool, points in front of both cameras.
         candidates: list of the 4 (T_21, X_c1, inFront), for the figure and table.
    """
    candidates = []
    for T in cvl.decomposeEssential(E_21):
        X = cvl.triangulateRaysPlanes(v1, v2, np.eye(4), cvl.invert_transform(T))
        X_c2 = T @ X
        inFront = (np.sum(X[:3] * v1, axis=0) > 0) & (np.sum(X_c2[:3] * v2, axis=0) > 0)
        candidates.append((T, X, inFront))
    best = int(np.argmax([c[2].sum() for c in candidates]))
    T_21, X_c1, inFront = candidates[best]
    return T_21, X_c1, inFront, candidates


def triangulationAngles(X_w, T_w_c1, T_w_c2):
    """
    Angle (deg) at each 3D point between the directions to the two optical centres.
    Small angle -> rays almost parallel -> badly conditioned depth.
     -input:  X_w (4xN) or (3xN); T_w_c1, T_w_c2 (4x4).
     -output: (N,) degrees.
    """
    a = X_w[:3] - T_w_c1[:3, 3:4]
    b = X_w[:3] - T_w_c2[:3, 3:4]
    c = np.sum(a * b, axis=0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def angularResiduals(X_w, T_w_c, v):
    """
    Angular reprojection error (rad): angle between the observed ray v and the
    direction to the 3D point in that camera. Ray version of the Lab 3/4
    reprojection error (rad * fx ~ pixels near the image centre).
     -input:  X_w (4xN) homogeneous; T_w_c (4x4); v (3xN) unit rays.
     -output: (N,) radians.
    """
    X_c = cvl.invert_transform(T_w_c) @ X_w
    c = np.sum(X_c[:3] * v, axis=0) / np.linalg.norm(X_c[:3], axis=0)
    return np.arccos(np.clip(c, -1.0, 1.0))


#########################################################################
#--Map: triangulation of tracks with N views (step 7, reused in step 10)
#########################################################################
def trackRays(tracks, trackIds, cams, v):
    """
    Rays of some tracks in some cameras.
     -input:
         tracks: (nTracks x nImages) keypoint index per image, -1 = not seen (step 5).
         trackIds: (N,) rows of tracks to use.
         cams: list of n image indices.
         v: list of (3xN_i) rays per image (step 3).
     -output:
         vList: list of n (3xN) rays (zero column where the track is not seen).
         valid: (n x N) bool, track seen in that camera.
    """
    vList, valid = [], []
    for k in cams:
        idx = tracks[trackIds, k]
        ok = idx >= 0
        vk = np.zeros((3, len(trackIds)))
        vk[:, ok] = v[k][:, idx[ok]]
        vList.append(vk)
        valid.append(ok)
    return vList, np.array(valid)


def triangulateRaysPlanesN(vList, T_list, valid):
    """
    N-view version of Lab 5 cvl.triangulateRaysPlanes. Each observing camera gives
    the two planes of its ray (cvl.planesFromRay), moved to W with Pi_w = T_cw^T Pi_c;
    all of them are stacked in A (2n x 4) and A X_w = 0 is solved by SVD.
    A camera that does not see the point contributes zero rows (no effect).
    With two cameras it gives exactly the Lab 5 result.
     -input:
         vList: list of n (3xN) rays; T_list: list of n (4x4) T_w_c;
         valid: (n x N) bool, which cameras see each point (>= 2 per point).
     -output:
         X_w: (4xN) homogeneous points in W (last row = 1).
    """
    n, N = valid.shape
    A = np.zeros((N, 2 * n, 4))
    for c, (vc, T) in enumerate(zip(vList, T_list)):
        T_cw = cvl.invert_transform(T)
        Pi_sym, Pi_perp = cvl.planesFromRay(vc)
        A[:, 2 * c] = ((T_cw.T @ Pi_sym) * valid[c]).T
        A[:, 2 * c + 1] = ((T_cw.T @ Pi_perp) * valid[c]).T
    _, _, Vt = np.linalg.svd(A)                   # one SVD per point (batched)
    X_w = Vt[:, -1, :].T
    return X_w / X_w[3]


def triangulationQuality(X_w, vList, T_list, valid):
    """
    Per point checks used to filter the map:
        inFront:  in front along its ray (dot(X_c, v) > 0) in EVERY observing camera
        maxRes:   largest angular residual over the observing cameras (rad)
        maxAngle: largest triangulation angle over the pairs of observing cameras (deg)
     -input:  as triangulateRaysPlanesN, plus X_w (4xN).
     -output: inFront (N,) bool, maxRes (N,), maxAngle (N,).
    """
    n, N = valid.shape
    inFront, maxRes, maxAngle = np.ones(N, bool), np.zeros(N), np.zeros(N)
    for c, (vc, T) in enumerate(zip(vList, T_list)):
        X_c = cvl.invert_transform(T) @ X_w
        inFront &= (np.sum(X_c[:3] * vc, axis=0) > 0) | ~valid[c]
        maxRes = np.where(valid[c], np.maximum(maxRes, angularResiduals(X_w, T, vc)), maxRes)
    for a in range(n):
        for b in range(a + 1, n):
            ang = triangulationAngles(X_w, T_list[a], T_list[b])
            maxAngle = np.where(valid[a] & valid[b], np.maximum(maxAngle, ang), maxAngle)
    return inFront, maxRes, maxAngle
