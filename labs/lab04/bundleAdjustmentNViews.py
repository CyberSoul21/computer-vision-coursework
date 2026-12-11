#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 4 - Section 4
#
# Title: 4)Bundle Adjustment Generalized N-View
#
#####################################################################################
#
# Authors: Wilson Javier Almario, 962449
#
#####################################################################################

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvLibrary import *
from plotGroundTruth import *

outPutPath = "output/"


# ############################################################################
# PARAMETERIZATION
# ############################################################################
# Reference frame = camera 1. Gauge freedom (7 DoF: rotation, translation, scale)
# is removed by fixing camera 1 and the norm of t_21:
#   - Camera 1:       T_11 = I                        -> 0 parameters
#   - Camera 2:       R_21 (3, so(3)) + t_21 (2, unit-norm direction: azimuth, elevation)
#                                                     -> 5 parameters
#   - Camera k >= 3:  R_k1 (3, so(3)) + t_k1 (3, free) -> 6 parameters
#   - 3D points:      X1 (3 per point, camera 1 frame)
# Op = [theta_2, angles_2, theta_3, t_3, ..., theta_N, t_N, X1 (flattened)]
# Size = 5 + 6*(nCams-2) + 3*nPoints
# ############################################################################

def packParamsNViews(T_list, X1):
    """
    Build the optimization vector from the camera poses and the 3D points.
    -input:
        T_list: list of nCams-1 (4x4) poses [T_21, T_31, ..., T_N1] (T_k1 = T_ck_c1).
                T_21 must have unit-norm translation.
        X1: (3xnPoints) 3D points in camera 1 frame
    -output:
        Op: (5 + 6*(nCams-2) + 3*nPoints,) parameter vector
    """
    # Camera 2: rotation (3) + translation direction (2)
    params = [rotationMatrixToTheta(T_list[0][:3, :3]),
              anglesFromUnitVector(T_list[0][:3, 3])]
    # Cameras 3..N: rotation (3) + full translation (3)
    for T_k1 in T_list[1:]:
        params.append(rotationMatrixToTheta(T_k1[:3, :3]))
        params.append(T_k1[:3, 3])
    params.append(X1.flatten())
    return np.hstack(params)


def unpackParamsNViews(Op, nCams, nPoints):
    """
    Inverse of packParamsNViews.
    -input:
        Op: parameter vector
        nCams: total number of cameras (including camera 1)
        nPoints: number of 3D points
    -output:
        T_list: list of nCams-1 (4x4) poses [T_21, T_31, ..., T_N1]
        X1: (3xnPoints) 3D points in camera 1 frame
    """
    T_list = []
    # Camera 2: 5 parameters
    R_21 = thetaToRotationMatrix(Op[0:3])
    t_21 = unitVectorFromAngles(Op[3:5])
    T_list.append(assemble_transform(R_21, t_21))
    # Cameras 3..N: 6 parameters each
    idx = 5
    for _ in range(nCams - 2):
        R_k1 = thetaToRotationMatrix(Op[idx:idx + 3])
        t_k1 = Op[idx + 3:idx + 6]
        T_list.append(assemble_transform(R_k1, t_k1))
        idx += 6
    X1 = Op[idx:].reshape(3, nPoints)
    return T_list, X1


def resBundleProjectionNViews(Op, xData_list, K_c, nCams, nPoints):
    """
    Residual function for bundle adjustment with N views.
    -input:
        Op: parameter vector (see packParamsNViews)
        xData_list: list of nCams (2xnPoints or 3xnPoints) observed points, one per image
        K_c: (3x3) calibration matrix (same for all cameras)
        nCams: number of cameras
        nPoints: number of 3D points
    -output:
        res: (2*nCams*nPoints,) residuals [image 1 (x,y per point), image 2, ..., image N]
    """
    T_list, X1 = unpackParamsNViews(Op, nCams, nPoints)
    X1_h = np.vstack((X1, np.ones((1, nPoints))))

    # Camera 1 is the reference: [I | 0]; the rest use [R_k1 | t_k1]
    T_all = [np.eye(4)] + T_list

    res = []
    for T_k1, xData in zip(T_all, xData_list):
        x_proj = projectPoints(computeProjectionMatrix(K_c, T_k1), X1_h)
        res.append((xData[:2, :] - x_proj).flatten(order='F'))   # [x_0, y_0, x_1, y_1, ...]
    return np.hstack(res)


def bundleAdjustmentNViews(xData_list, K_c, T_init_list, X1_init, normal_t12):
    """
    Bundle adjustment with N views (camera 1 = reference frame).
    The initial guess can be in any scale: it is normalized so that ||t_21|| = 1,
    optimized, and finally scaled with the ground-truth baseline normal_t12.
    -input:
        xData_list: list of nCams (2xnPoints) observed points [x1Data, x2Data, ..., xNData]
        K_c: (3x3) calibration matrix
        T_init_list: list of nCams-1 (4x4) initial poses [T_21, T_31, ..., T_N1]
        X1_init: (3xnPoints) initial 3D points in camera 1 frame
        normal_t12: ground-truth baseline ||t_12|| (metres)
    -output:
        T_opt_list: list of nCams-1 (4x4) optimized poses, scaled to metres
        X1_opt: (3xnPoints) optimized 3D points, scaled to metres
        res_initial: initial residuals
        res_final: final residuals
    """
    nCams = len(xData_list)
    nPoints = X1_init.shape[1]

    # 1. Normalize the initial guess to ||t_21|| = 1 (same scale for ALL translations and points)
    s = np.linalg.norm(T_init_list[0][:3, 3])
    T_init_norm = []
    for T_k1 in T_init_list:
        T = T_k1.copy()
        T[:3, 3] /= s
        T_init_norm.append(T)
    X1_init_norm = X1_init / s

    Op_init = packParamsNViews(T_init_norm, X1_init_norm)

    print(f"Initial parameters: {len(Op_init)} values")
    print(f"  - Camera 1: 0 parameters (reference frame)")
    print(f"  - Camera 2: 5 parameters (rotation 3 + translation direction 2)")
    print(f"  - Cameras 3..{nCams}: {6 * (nCams - 2)} parameters (6 each)")
    print(f"  - 3D points: {3 * nPoints} parameters")
    print(f"Residuals: {2 * nCams * nPoints} values")
    print()

    # 2. Initial residuals
    res_initial = resBundleProjectionNViews(Op_init, xData_list, K_c, nCams, nPoints)

    # 3. Optimization
    print("Running N-view bundle adjustment...")
    result = scOptim.least_squares(
        resBundleProjectionNViews,
        Op_init,
        args=(xData_list, K_c, nCams, nPoints),
        method='lm',
        verbose=1
    )
    res_final = result.fun
    print(f"Optimization success: {result.success}  (function evaluations: {result.nfev})")
    print()

    # 4. Extract and scale to metres: all translations and points by the SAME factor
    T_opt_list, X1_opt = unpackParamsNViews(result.x, nCams, nPoints)
    for T in T_opt_list:
        T[:3, 3] *= normal_t12
    X1_opt = X1_opt * normal_t12

    return T_opt_list, X1_opt, res_initial, res_final


def plotResidualsNViews(images, xData_list, xProj_list, labelMessage, title, fileName):
    """Observed vs projected points in each image (one subplot per camera)."""
    nCams = len(images)
    fig, axes = plt.subplots(1, nCams, figsize=(7 * nCams, 6))
    for k in range(nCams):
        ax = axes[k]
        if images[k] is not None:
            ax.imshow(cv2.cvtColor(images[k], cv2.COLOR_BGR2RGB))
            h, w = images[k].shape[:2]
            ax.set_xlim([0, w])
            ax.set_ylim([h, 0])  # Invert Y axis for image coordinates
        x, xp = xData_list[k], xProj_list[k]
        plt.sca(ax)                       # plotResidual draws on the current axes
        plotResidual(x, xp, 'k-')
        ax.plot(x[0, :], x[1, :], 'rx', label='Observed', markersize=10, markeredgewidth=2)
        ax.plot(xp[0, :], xp[1, :], 'bo', label=labelMessage,
                markersize=8, fillstyle='none', markeredgewidth=2)
        ax.set_title(f'Image {k + 1} - ' + title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
    plt.tight_layout()
    plt.savefig(outPutPath + fileName, dpi=150, bbox_inches='tight')
    print("* Saved: " + fileName)
    plt.show(block=True)


if __name__ == '__main__':
    print("Bundle Adjustment (ALL 3 cameras) - N-view")

    # ########################################
    # LOAD DATA
    # ########################################
    Kc     = np.loadtxt(DATA_LAB + 'K_c.txt')
    T_w_c1 = np.loadtxt(DATA_LAB + 'T_w_c1.txt')
    T_w_c2 = np.loadtxt(DATA_LAB + 'T_w_c2.txt')
    T_w_c3 = np.loadtxt(DATA_LAB + 'T_w_c3.txt')
    X_w    = np.loadtxt(DATA_LAB + 'X_w.txt')

    x1Data = np.loadtxt(DATA_LAB + 'x1Data.txt')
    x2Data = np.loadtxt(DATA_LAB + 'x2Data.txt')
    x3Data = np.loadtxt(DATA_LAB + 'x3Data.txt')
    xData_list = [x1Data, x2Data, x3Data]
    nCams = len(xData_list)

    images = [cv2.imread(DATA_LAB + f'image{k}.png') for k in range(1, nCams + 1)]

    # Initial guess: 2-view BA (bundleAdjustment.py) + PnP for camera 3 (already in metres)
    X1_ini   = np.loadtxt(DATA_LAB + 'X1_opt.txt')
    T_21_ini = np.loadtxt(DATA_LAB + 'T_21_opt.txt')

    nPoints = X1_ini.shape[1]
    imagePoints = np.ascontiguousarray(x3Data[0:2, :].T).reshape((nPoints, 1, 2))
    _, rvec, tvec = cv2.solvePnP(X1_ini.T, imagePoints, Kc, None, flags=cv2.SOLVEPNP_EPNP)
    T_31_ini = assemble_transform(thetaToRotationMatrix(rvec.flatten()), tvec)

    # Ground truth in camera 1 frame: T_k1 = T_ck_c1 = T_ck_w @ T_w_c1
    T_c1_w = invert_transform(T_w_c1)
    T_GT_list = [invert_transform(T_w_c2) @ T_w_c1,
                 invert_transform(T_w_c3) @ T_w_c1]
    X1_GT = (T_c1_w @ X_w)[:3, :]
    normal_t12 = np.linalg.norm(T_GT_list[0][:3, 3])   # ground-truth baseline (metres)
    print(f"Ground-truth baseline ||t_12||: {normal_t12:.6f} m")
    print()

    # ########################################
    # STEP 1: N-view bundle adjustment
    # ########################################
    print("STEP 1: N-view Bundle Adjustment...")
    print("-" * 80)

    T_init_list = [T_21_ini, T_31_ini]
    T_opt_list, X1_opt, res_init, res_final = bundleAdjustmentNViews(
        xData_list, Kc, T_init_list, X1_ini, normal_t12)

    # ########################################
    # STEP 2: Compare with ground truth
    # ########################################
    print("STEP 2: Comparison with Ground Truth...")
    print("-" * 80)

    T_all_init = [np.eye(4)] + T_init_list
    T_all_opt = [np.eye(4)] + T_opt_list
    rms_init = [reprojectionError(computeProjectionMatrix(Kc, T), X1_ini, x)
                for T, x in zip(T_all_init, xData_list)]
    rms_final = [reprojectionError(computeProjectionMatrix(Kc, T), X1_opt, x)
                 for T, x in zip(T_all_opt, xData_list)]
    print("Reprojection RMS error (pixels):   initial (BA 2 views + PnP)  ->  N-view BA")
    for k in range(nCams):
        print(f"  Image {k + 1}: {rms_init[k]:10.4f}  ->  {rms_final[k]:.4f}")
    print()

    print("Camera poses (T_k1, camera 1 frame):   initial  ->  N-view BA")
    for k, (T_ini, T_opt, T_gt) in enumerate(zip(T_init_list, T_opt_list, T_GT_list), start=2):
        print(f"  Camera {k}:")
        print(f"    Rotation error:              {rotationError(T_ini[:3, :3], T_gt[:3, :3]):.4f}  ->  "
              f"{rotationError(T_opt[:3, :3], T_gt[:3, :3]):.4f} deg")
        print(f"    Translation error:           {np.linalg.norm(T_ini[:3, 3] - T_gt[:3, 3]):.4f}  ->  "
              f"{np.linalg.norm(T_opt[:3, 3] - T_gt[:3, 3]):.4f} m")
        print(f"    Translation direction error: {translationDirectionError(T_ini[:3, 3], T_gt[:3, 3]):.4f}  ->  "
              f"{translationDirectionError(T_opt[:3, 3], T_gt[:3, 3]):.4f} deg")
    print()

    m0, md0, r0 = pointsError(X1_ini, X1_GT)
    m1, md1, r1 = pointsError(X1_opt, X1_GT)
    print("3D points error (mean / median / rmse, m):")
    print(f"  initial:   {m0:.4f} / {md0:.4f} / {r0:.4f}")
    print(f"  N-view BA: {m1:.4f} / {md1:.4f} / {r1:.4f}")
    print()

    # ########################################
    # STEP 3: Visualization
    # ########################################
    print("STEP 3: Visualization...")
    print("-" * 80)

    # 1. Residuals in the 3 images
    X1_opt_h = np.vstack((X1_opt, np.ones((1, nPoints))))
    xProj_list = [projectPoints(computeProjectionMatrix(Kc, T), X1_opt_h) for T in T_all_opt]
    plotResidualsNViews(images, xData_list, xProj_list, 'Projected (N-view BA)',
                        'N-view BA Residuals', '04_residuals_nviews.png')

    # 2. 3D: drawRefSystem needs T_c1_ck (camera k seen from camera 1) -> invert T_k1
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    drawRefSystem(ax, np.eye(4), '-', 'C1')
    for k, (T_opt, T_gt) in enumerate(zip(T_opt_list, T_GT_list), start=2):
        drawRefSystem(ax, invert_transform(T_opt), '--', f'C{k}_opt')
        drawRefSystem(ax, invert_transform(T_gt), '-', f'C{k}_GT')
    ax.scatter(X1_opt[0, :], X1_opt[1, :], X1_opt[2, :],
               c='blue', marker='o', label='Optimized points (N-view BA)')
    ax.scatter(X1_GT[0, :], X1_GT[1, :], X1_GT[2, :],
               c='black', marker='^', alpha=0.5, label='Ground truth')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title('3D Reconstruction - N-view Bundle Adjustment')
    plt.savefig(outPutPath + '04_3d_reconstruction_nviews.png', dpi=150, bbox_inches='tight')
    print("* Saved: 04_3d_reconstruction_nviews.png")
    plt.show()

    print("\n" + "=" * 80)
    print("N-VIEW BUNDLE ADJUSTMENT COMPLETED!")
    print("=" * 80)
