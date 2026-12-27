"""
fisheyeSfM.py - New functions of the final project: SfM with a fisheye
(Kannala-Brandt) camera, working with unit rays instead of pixels.

Built on top of cvLibrary.py (the lab library): lab functions are reused,
not copied. Each function says which lab method it adapts.
"""
import collections
import itertools

import cv2
import numpy as np
import scipy.optimize as scOptim
from scipy.sparse import lil_matrix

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
    if v1.shape[1] < 8:
        return None
    A = np.einsum('in,jn->nij', v2, v1).reshape(-1, 9)   # row k = kron(v2_k, v1_k)
    _, S, Vt = np.linalg.svd(A)
    if S[7] < 1e-12:                    # degenerate sample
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
    # At an epipole the plane is undefined. Reject that observation.
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.abs(np.sum(v2 * n2, axis=0)) / np.linalg.norm(n2, axis=0)
        s1 = np.abs(np.sum(v1 * n1, axis=0)) / np.linalg.norm(n1, axis=0)
    error = 0.5 * (np.arcsin(np.clip(s1, 0, 1)) + np.arcsin(np.clip(s2, 0, 1)))
    return np.where(np.isfinite(s1) & np.isfinite(s2), error, np.inf)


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
    Approximate parallax of each match: angle (deg) between v2 and R_21 v1 after removing the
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
#--View-graph loop consistency (step 4b)
#########################################################################
def relativeRotations(pairs, v):
    """
    Relative rotation of every graph edge from its E (recoverPoseFromRays, i.e.
    Lab 3 recoverPoseFromEssential with ray cheirality).
     -input:
         pairs: dict (i, j) -> (E_ji, idx), idx (Nx2) inlier keypoint indices.
         v: list of (3xN) rays per image.
     -output:
         R: dict (i, j) -> (3x3) R_ji, rotation from camera i to camera j.
    """
    R = {}
    for (i, j), (E, idx) in pairs.items():
        with np.errstate(divide='ignore', invalid='ignore'):
            best, candidates = recoverPoseFromRays(E, v[i][:, idx[:, 0]], v[j][:, idx[:, 1]])
        R[i, j] = candidates[best][0][:3, :3]
    return R


def tripletLoopErrors(R):
    """
    Rotation loop error of every triplet a < b < c whose three edges exist:
    angle between R_cb R_ba (a -> b -> c) and R_ca (a -> c), with Lab 3
    cvl.rotationError. Zero for a rigid scene and exact pairwise rotations.
     -input:  R: dict (i, j) -> R_ji with i < j.
     -output: list of (a, b, c, error_deg).
    """
    edges = set(R)
    nodes = sorted({k for e in edges for k in e})
    loops = []
    for a, b, c in itertools.combinations(nodes, 3):
        if (a, b) in edges and (b, c) in edges and (a, c) in edges:
            err = cvl.rotationError(R[b, c] @ R[a, b], R[a, c])
            loops.append((a, b, c, float(err)))
    return loops


def largestComponent(edges):
    """Edges of the largest connected component of the graph (union-find)."""
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, j in edges:
        parent[find(i)] = find(j)
    roots = collections.Counter(find(k) for k in list(parent))
    if not roots:
        return set()
    best = roots.most_common(1)[0][0]
    return {e for e in edges if find(e[0]) == best}


def filterViewGraph(edges, loops, maxDeg, minTriplets=1):
    """
    Keep the edges that close at least minTriplets triplets with loop error
    below maxDeg, then the largest connected component of those edges.
     -input:
         edges: iterable of (i, j) graph edges (i < j).
         loops: output of tripletLoopErrors.
     -output:
         kept: set of (i, j) edges.
         nGood: dict (i, j) -> number of consistent triplets of that edge.
    """
    nGood = {e: 0 for e in edges}
    for a, b, c, err in loops:
        if err < maxDeg:
            for e in ((a, b), (b, c), (a, c)):
                nGood[e] += 1
    kept = largestComponent({e for e, n in nGood.items() if n >= minTriplets})
    return kept, nGood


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
def positiveDepth(X_c, rays):
    """Finite points on the forward half of their observed rays."""
    with np.errstate(invalid='ignore'):
        depth = np.sum(X_c[:3] * rays, axis=0)
    return np.isfinite(depth) & (depth > 0)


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
         best: index of the candidate with the most positive depths.
         candidates: list of the 4 (T_21, X_c1, inFront), for the figure and table.
    """
    candidates = []
    for T in cvl.decomposeEssential(E_21):
        with np.errstate(divide='ignore', invalid='ignore'):
            X = cvl.triangulateRaysPlanes(v1, v2, np.eye(4), cvl.invert_transform(T))
            X_c2 = T @ X
        inFront = positiveDepth(X, v1) & positiveDepth(X_c2, v2)
        candidates.append((T, X, inFront))
    best = int(np.argmax([c[2].sum() for c in candidates]))
    return best, candidates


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


# Two-view fisheye bundle adjustment (Lab 5 projection, Lab 4 unit baseline)

def resBundleFisheye(Op, x1Data, x2Data, K, D, nPoints):
    """Pixel residuals ordered as [du1, dv1, du2, dv2] for each point."""
    R_21 = cvl.thetaToRotationMatrix(Op[:3])
    t_21 = cvl.unitVectorFromAngles(Op[3:5])
    T_21 = cvl.assemble_transform(R_21, t_21)
    X = np.vstack((Op[5:].reshape(3, nPoints), np.ones(nPoints)))

    # Camera 1 defines the world frame.
    x1Proj = cvl.kannalaBrandtProjection(X, K, D)
    x2Proj = cvl.kannalaBrandtProjection(T_21 @ X, K, D)

    res = np.vstack((x1Data[:2] - x1Proj[:2], x2Data[:2] - x2Proj[:2]))
    return res.T.flatten()


def bundleAdjustmentFisheye(x1Data, x2Data, K, D, T_21_init, X_init):
    """Refine the relative pose and 3D points with fixed calibration and unit baseline."""
    nPoints = x1Data.shape[1]
    if nPoints < 5 or x2Data.shape[1] != nPoints or X_init.shape[1] != nPoints:
        raise ValueError('BA needs at least five corresponding points in both views.')
    if not np.isclose(np.linalg.norm(T_21_init[:3, 3]), 1.0):
        raise ValueError('The initial map must use a unit baseline.')

    # Three rotation parameters, two translation angles and 3N coordinates.
    theta = cvl.rotationMatrixToTheta(T_21_init[:3, :3])
    angles = cvl.anglesFromUnitVector(T_21_init[:3, 3])
    Op_init = np.hstack((theta, angles, X_init[:3].flatten()))

    args = (x1Data, x2Data, K, D, nPoints)
    res_initial = resBundleFisheye(Op_init, *args)
    result = scOptim.least_squares(resBundleFisheye, Op_init, args=args, method='lm')
    if not result.success:
        raise RuntimeError(result.message)

    R_opt = cvl.thetaToRotationMatrix(result.x[:3])
    t_opt = cvl.unitVectorFromAngles(result.x[3:5])
    T_21_opt = cvl.assemble_transform(R_opt, t_opt)
    X_opt = np.vstack((result.x[5:].reshape(3, nPoints), np.ones(nPoints)))
    return T_21_opt, X_opt, res_initial, result.fun


# Camera pose from a fixed map (step 09)

def poseFromRays(X_w, v):
    """Lab 4 EPnP on forward rays. Return camera-to-world, as in the map."""
    if np.any(v[2] <= 1e-6):
        return None
    xy = (v[:2] / v[2]).T.copy()
    ok, rvec, t = cv2.solvePnP(X_w[:3].T.copy(), xy, np.eye(3), None,
                              flags=cv2.SOLVEPNP_EPNP)
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(t).all():
        return None
    R = cvl.thetaToRotationMatrix(rvec.ravel())
    return cvl.invert_transform(cvl.assemble_transform(R, t))


def poseResidualsRays(T_w_c, X_w, v):
    """Adapt our angular residual to the Lab 3 RANSAC argument order."""
    return angularResiduals(X_w, T_w_c, v)


def resPoseFisheye(Op, X_w, x, K, D):
    """Pixel residuals for one camera. Only its six pose parameters vary."""
    T_cw = cvl.assemble_transform(cvl.thetaToRotationMatrix(Op[:3]), Op[3:])
    projected = cvl.kannalaBrandtProjection(T_cw @ X_w, K, D)
    return (x[:2] - projected[:2]).T.flatten()


def refinePoseFisheye(T_w_c, X_w, x, K, D):
    """Refine the world-to-camera transform, preserving the map's scale."""
    T_cw = cvl.invert_transform(T_w_c)
    theta = cvl.rotationMatrixToTheta(T_cw[:3, :3])
    initial = np.hstack((theta, T_cw[:3, 3]))
    result = scOptim.least_squares(resPoseFisheye, initial, args=(X_w, x, K, D),
                                   method='lm')
    if not result.success:
        raise RuntimeError(result.message)
    R = cvl.thetaToRotationMatrix(result.x[:3])
    return cvl.invert_transform(cvl.assemble_transform(R, result.x[3:]))


def estimatePose(X_w, x, v, K, D, thresholdPx, maxAttempts, seed):
    """EPnP in Lab 3 RANSAC, then refine and recheck in original fisheye pixels."""
    if X_w.shape[1] < 4:
        return None
    initial, inliers, _ = cvl.ransac(
        X_w, v, 4, poseFromRays, poseResidualsRays, thresholdPx / K[0, 0],
        maxAttempts=maxAttempts, seed=seed
    )
    if initial is None or inliers.sum() < 4:
        return None

    pose = initial
    for _ in range(3):
        pose = refinePoseFisheye(pose, X_w[:, inliers], x[:, inliers], K, D)
        X_c = cvl.invert_transform(pose) @ X_w
        projected = cvl.kannalaBrandtProjection(X_c, K, D)
        errors = np.linalg.norm(x[:2] - projected[:2], axis=0)
        updated = positiveDepth(X_c, v) & (errors < thresholdPx)
        if updated.sum() < 4:
            return None
        if np.array_equal(updated, inliers):
            break
        inliers = updated

    x0 = cvl.kannalaBrandtProjection(cvl.invert_transform(initial) @ X_w, K, D)
    before = np.linalg.norm(x[:2] - x0[:2], axis=0)
    return pose, inliers, before, errors


# Step 10A: Lab 5 triangulation with two or more cameras

def triangulateRaysPlanesN(rays, poses):
    """Triangulate one point from unit rays and camera-to-world poses."""
    rows = []
    for ray, T_wc in zip(rays, poses, strict=True):
        # Each ray is the intersection of two planes. Express both in the world.
        T_cw = cvl.invert_transform(T_wc)
        for plane in cvl.planesFromRay(ray):
            rows.append((T_cw.T @ plane).ravel())

    if len(rows) < 4:
        return None
    _, s, Vt = np.linalg.svd(rows)
    X = Vt[-1]
    if s[2] < 1e-12 or abs(X[3]) < 1e-12:
        return None
    return (X / X[3]).reshape(4, 1)


def triangulateNewPoints(tracks, candidates, poses, rays, maxError, minAngle):
    """Keep tracks with positive depths, small errors (rad) and enough parallax (deg)."""
    points, ids = [], []
    for track in candidates:
        cameras = [k for k in poses if tracks[track, k] >= 0]
        views = [poses[k] for k in cameras]
        bearings = [rays[k][:, tracks[track, k]] for k in cameras]

        X = triangulateRaysPlanesN(bearings, views)
        if X is None:
            continue

        # A small angle to the observed ray also guarantees positive depth.
        errors = [angularResiduals(X, T, v[:, None])[0] for T, v in zip(views, bearings)]
        if not np.all(np.array(errors) < maxError):
            continue

        # At least one pair must give a well-conditioned depth estimate.
        angles = [triangulationAngles(X, A, B)[0] for A, B in itertools.combinations(views, 2)]
        if max(angles) >= minAngle:
            points.append(X)
            ids.append(track)

    X_new = np.hstack(points) if points else np.empty((4, 0))
    return X_new, np.array(ids, dtype=int)


# Step 10B: Lab 4 N-view BA with Lab 5 projection and missing observations.

def packParamsFisheyeNViews(poses, X_w):
    """Camera 1 defines the world. Camera 2 fixes scale with a unit baseline."""
    params = []
    for i, T_wc in enumerate(poses[1:], start=1):
        T_cw = cvl.invert_transform(T_wc)
        params.append(cvl.rotationMatrixToTheta(T_cw[:3, :3]))
        t = T_cw[:3, 3]
        params.append(cvl.anglesFromUnitVector(t) if i == 1 else t)
    # Store xyz together for each point, matching the Jacobian column order.
    params.append(X_w[:3].T.flatten())
    return np.concatenate(params)


def unpackParamsFisheyeNViews(Op, nCams):
    """Return world-to-camera transforms and homogeneous world points."""
    transforms = [np.eye(4)]
    start = 0
    for i in range(1, nCams):
        R = cvl.thetaToRotationMatrix(Op[start:start + 3])
        start += 3
        if i == 1:
            t = cvl.unitVectorFromAngles(Op[start:start + 2])
            start += 2
        else:
            t = Op[start:start + 3]
            start += 3
        transforms.append(cvl.assemble_transform(R, t))

    xyz = Op[start:].reshape(-1, 3).T
    return transforms, np.vstack((xyz, np.ones(xyz.shape[1])))


def resBundleFisheyeNViews(Op, views, K, D):
    """Each view contains the visible point columns and their measured pixels."""
    transforms, X_w = unpackParamsFisheyeNViews(Op, len(views))
    residuals = []
    for T_cw, (cols, pixels) in zip(transforms, views):
        projected = cvl.kannalaBrandtProjection(T_cw @ X_w[:, cols], K, D)
        residuals.append((pixels - projected[:2]).T)
    return np.vstack(residuals).flatten()


def bundleSparsity(views, nPoints):
    """Each pair of pixel residuals depends on one camera and one 3D point."""
    nObs = sum(len(cols) for cols, _ in views)
    nPose = 5 + 6 * (len(views) - 2)
    A = lil_matrix((2 * nObs, nPose + 3 * nPoints), dtype=int)
    row = start = 0
    for i, (cols, _) in enumerate(views):
        width = 0 if i == 0 else (5 if i == 1 else 6)
        for point in cols:
            xyz = nPose + 3 * point
            A[row:row + 2, start:start + width] = 1
            A[row:row + 2, xyz:xyz + 3] = 1
            row += 2
        start += width
    return A.tocsr()


def bundleAdjustmentFisheyeNViews(poses, X_w, views, K, D):
    """Optimise verified observations in camera order, returning camera-to-world poses."""
    if not np.allclose(poses[0], np.eye(4)) or not np.isclose(np.linalg.norm(poses[1][:3, 3]), 1):
        raise ValueError('Expected the world camera first and a unit baseline second.')

    initial = packParamsFisheyeNViews(poses, X_w)
    args = (views, K, D)
    before = resBundleFisheyeNViews(initial, *args)
    result = scOptim.least_squares(
        resBundleFisheyeNViews, initial, args=args, method='trf',
        jac_sparsity=bundleSparsity(views, X_w.shape[1]), x_scale='jac',
        loss='soft_l1', f_scale=1.0, max_nfev=200
    )
    if not result.success:
        raise RuntimeError(result.message)

    transforms, points = unpackParamsFisheyeNViews(result.x, len(views))
    refined = [cvl.invert_transform(T) for T in transforms]
    return refined, points, before.reshape(-1, 2), result.fun.reshape(-1, 2)
