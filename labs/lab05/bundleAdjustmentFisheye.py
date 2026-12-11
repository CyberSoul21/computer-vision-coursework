#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 5
#
# Title: Bundle adjustment using a calibrated stereo with fisheyes (4 cameras)
#
#####################################################################################
#####################################################################################
#
# Authors: Wilson Javier Almario, 962449
# Date: 11 December 2026
#
#####################################################################################

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lab04")))

from cvLibrary import *
from plotGroundTruth import drawRefSystem, plotResidual, plotNumbered3DPoints

outPutPath = "output/"
CAM_NAMES = ['Camera 1 pose A', 'Camera 2 pose A', 'Camera 1 pose B', 'Camera 2 pose B']
IMG_NAMES = ['fisheye1_frameA.png', 'fisheye2_frameA.png', 'fisheye1_frameB.png', 'fisheye2_frameB.png']


def rmsPerCamera(res):
    """RMS reprojection error of each camera from the residual vector (8 per point)."""
    r = res.reshape(-1, 8)
    return [np.sqrt(np.mean(r[:, 2*k:2*k+2]**2) * 2) for k in range(4)]


def poseErrors(T_est, T_gt):
    """Rotation error [deg] and translation error [mm] between two poses."""
    eR = rotationError(T_est[:3, :3], T_gt[:3, :3])
    et = 1000 * np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3])
    return eR, et


def projectFourCameras(T_wAwB, X):
    """Project the 3D points (W_A) to the 4 cameras."""
    T_c1w, T_c2w = invert_transform(T_wc1), invert_transform(T_wc2)
    T_wBwA = invert_transform(T_wAwB)
    return [kannalaBrandtProjection(T_c1w @ X, K_1, D1_k),
            kannalaBrandtProjection(T_c2w @ X, K_2, D2_k),
            kannalaBrandtProjection(T_c1w @ T_wBwA @ X, K_1, D1_k),
            kannalaBrandtProjection(T_c2w @ T_wBwA @ X, K_2, D2_k)]


def plotResidualsFourCameras(xData, xProj, title, fileName):
    fig = plt.figure(figsize=(16, 16))
    for k in range(4):
        plt.subplot(2, 2, k + 1)
        plt.imshow(plt.imread(DATA_LAB + IMG_NAMES[k]), cmap='gray')
        plotResidual(xData[k], xProj[k], 'y-')
        plt.plot(xData[k][0, :], xData[k][1, :], 'bo', markersize=4, label='Observed')
        plt.plot(xProj[k][0, :], xProj[k][1, :], 'rx', markersize=6, label='Projected')
        plt.title(CAM_NAMES[k])
        plt.legend()
        plt.axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(outPutPath + fileName, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':

    np.set_printoptions(precision=4, linewidth=1024, suppress=True)
    os.makedirs(outPutPath, exist_ok=True)

    # Calibration of the stereo fisheye system
    K_1 = np.loadtxt(DATA_LAB + 'K_1.txt')
    K_2 = np.loadtxt(DATA_LAB + 'K_2.txt')
    D1_k = np.loadtxt(DATA_LAB + 'D1_k_array.txt')
    D2_k = np.loadtxt(DATA_LAB + 'D2_k_array.txt')
    T_wc1 = np.loadtxt(DATA_LAB + 'T_wc1.txt')
    T_wc2 = np.loadtxt(DATA_LAB + 'T_wc2.txt')

    # Poses of the rig
    T_wAwB_gt = np.loadtxt(DATA_LAB + 'T_wAwB_gt.txt')
    T_wAwB_seed = np.loadtxt(DATA_LAB + 'T_wAwB_seed.txt')

    # Matches (3xN): cam1 A, cam2 A, cam1 B, cam2 B
    xData = [np.loadtxt(DATA_LAB + f'x{k}.txt') for k in range(1, 5)]
    nPoints = xData[0].shape[1]

    # ########################################
    # STEP 1: Initial 3D points (triangulation based on planes, pose A)
    # ########################################
    print("STEP 1: Initial 3D points from pose A triangulation...")
    print("-" * 80)
    v1 = kannalaBrandtUnprojection(xData[0], K_1, D1_k)
    v2 = kannalaBrandtUnprojection(xData[1], K_2, D2_k)
    X_init = triangulateRaysPlanes(v1, v2, T_wc1, T_wc2)
    print(f"* {nPoints} points triangulated\n")

    # ########################################
    # STEP 2: Bundle adjustment
    # ########################################
    print("STEP 2: Bundle adjustment (T_wAwB + 3D points)...")
    print("-" * 80)
    T_wAwB_opt, X_opt, res_initial, res_final = bundleAdjustmentFisheyeStereo(
        xData[0], xData[1], xData[2], xData[3],
        K_1, D1_k, K_2, D2_k, T_wc1, T_wc2,
        T_wAwB_seed, X_init)
    np.savetxt(DATA_LAB + 'T_wAwB_opt.txt', T_wAwB_opt)
    np.savetxt(DATA_LAB + 'X_w_BA.txt', X_opt)

    # ########################################
    # STEP 3: Results
    # ########################################
    print("\nSTEP 3: Results...")
    print("-" * 80)
    rms_init, rms_final = rmsPerCamera(res_initial), rmsPerCamera(res_final)
    print(f"{'Camera':<18}{'RMS initial [px]':>18}{'RMS final [px]':>18}")
    for k in range(4):
        print(f"{CAM_NAMES[k]:<18}{rms_init[k]:>18.4f}{rms_final[k]:>18.4f}")
    print(f"{'All':<18}{np.sqrt(np.mean(res_initial**2) * 2):>18.4f}"
          f"{np.sqrt(np.mean(res_final**2) * 2):>18.4f}")

    print("\nT_wAwB_gt:\n", T_wAwB_gt)
    print("T_wAwB_seed:\n", T_wAwB_seed)
    print("T_wAwB_opt:\n", T_wAwB_opt)

    eR_seed, et_seed = poseErrors(T_wAwB_seed, T_wAwB_gt)
    eR_opt, et_opt = poseErrors(T_wAwB_opt, T_wAwB_gt)
    print(f"\n{'Pose error vs GT':<18}{'Rotation [deg]':>18}{'Translation [mm]':>18}")
    print(f"{'Seed':<18}{eR_seed:>18.4f}{et_seed:>18.2f}")
    print(f"{'Optimized':<18}{eR_opt:>18.4f}{et_opt:>18.2f}")

    dX = 1000 * np.linalg.norm(X_opt[:3, :] - X_init[:3, :], axis=0)
    print(f"\n* 3D points moved by BA: mean {dX.mean():.2f} mm, max {dX.max():.2f} mm")

    # ########################################
    # STEP 4: Plots
    # ########################################
    plotResidualsFourCameras(xData, projectFourCameras(T_wAwB_seed, X_init),
                             'Residuals before bundle adjustment (seed)',
                             '03_residuals_initial.png')
    plotResidualsFourCameras(xData, projectFourCameras(T_wAwB_opt, X_opt),
                             'Residuals after bundle adjustment',
                             '03_residuals_final.png')

    fig3D = plt.figure(figsize=(10, 8))
    ax = fig3D.add_subplot(111, projection='3d')
    drawRefSystem(ax, np.eye(4), '-', 'W_A')
    drawRefSystem(ax, T_wc1, '-', 'C1_A')
    drawRefSystem(ax, T_wc2, '-', 'C2_A')
    drawRefSystem(ax, T_wAwB_opt, '-', 'W_B')
    drawRefSystem(ax, T_wAwB_opt @ T_wc1, '-', 'C1_B')
    drawRefSystem(ax, T_wAwB_opt @ T_wc2, '-', 'C2_B')
    drawRefSystem(ax, T_wAwB_gt, '--', 'W_B GT')
    ax.scatter(X_init[0, :], X_init[1, :], X_init[2, :], marker='x', color='g', label='Initial (planes)')
    ax.scatter(X_opt[0, :], X_opt[1, :], X_opt[2, :], marker='.', color='r', label='Bundle adjustment')
    plotNumbered3DPoints(ax, X_opt, 'r', 0.02)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title('3D reconstruction after bundle adjustment (4 fisheye cameras)')
    ax.legend()
    plt.savefig(outPutPath + '03_3d_reconstruction_BA.png', dpi=150, bbox_inches='tight')
    plt.show()
