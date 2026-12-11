#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 5
#
# Title: Triangulation based on planes with a calibrated fisheye stereo (Exercise 3.2)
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
from plotGroundTruth import drawRefSystem, plotResidual, plotNumberedImagePoints, plotNumbered3DPoints

outPutPath = "output/"
REF_POINTS = ("/home/javier/Documents/CV_2026/computerVision_Assignments/"
              "laboratory_assignments/05_lab/points3D_poseA.txt")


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

    # Matches pose A (3xN pixels)
    x1 = np.loadtxt(DATA_LAB + 'x1.txt')
    x2 = np.loadtxt(DATA_LAB + 'x2.txt')
    nPoints = x1.shape[1]

    # ########################################
    # STEP 1: Rays with Kannala-Brandt unprojection
    # ########################################
    print("STEP 1: Unprojection of the matches of pose A...")
    print("-" * 80)
    v1 = kannalaBrandtUnprojection(x1, K_1, D1_k)
    v2 = kannalaBrandtUnprojection(x2, K_2, D2_k)
    print(f"* {nPoints} rays per camera")

    # ########################################
    # STEP 2: Triangulation based on planes
    # ########################################
    print("\nSTEP 2: Triangulation based on planes...")
    print("-" * 80)
    X_w = triangulateRaysPlanes(v1, v2, T_wc1, T_wc2)
    print("X_w (first 5 points, W frame, meters):\n", X_w[:3, :5])
    np.savetxt(DATA_LAB + 'X_w_poseA.txt', X_w)

    # ########################################
    # STEP 3: Validation
    # ########################################
    print("\nSTEP 3: Validation...")
    print("-" * 80)

    # Points in front of both cameras
    z1 = (invert_transform(T_wc1) @ X_w)[2, :]
    z2 = (invert_transform(T_wc2) @ X_w)[2, :]
    print(f"* Points in front of both cameras: {np.sum((z1 > 0) & (z2 > 0))}/{nPoints}")
    print(f"* Depth range in W: {np.linalg.norm(X_w[:3, :], axis=0).min():.3f} - "
          f"{np.linalg.norm(X_w[:3, :], axis=0).max():.3f} m")

    # Reprojection error
    err1, x1_proj = kannalaBrandtReprojectionError(K_1, D1_k, T_wc1, X_w, x1)
    err2, x2_proj = kannalaBrandtReprojectionError(K_2, D2_k, T_wc2, X_w, x2)
    print(f"* Reprojection error camera 1: mean {err1.mean():.4f} px, max {err1.max():.4f} px")
    print(f"* Reprojection error camera 2: mean {err2.mean():.4f} px, max {err2.max():.4f} px")

    # Cross-check with the midpoint triangulation of the reference code
    if os.path.exists(REF_POINTS):
        X_ref = np.loadtxt(REF_POINTS).T  # Nx3 -> 3xN
        diff = np.linalg.norm(X_w[:3, :] - X_ref, axis=0)
        print(f"* Distance to reference (midpoint) points: mean {1000 * diff.mean():.3f} mm, "
              f"max {1000 * diff.max():.3f} mm")

    # ########################################
    # STEP 4: Plots
    # ########################################

    # Reprojection on both fisheye images
    img1 = plt.imread(DATA_LAB + 'fisheye1_frameA.png')
    img2 = plt.imread(DATA_LAB + 'fisheye2_frameA.png')
    fig = plt.figure(figsize=(16, 8))
    for k, (img, x, x_proj, name) in enumerate([(img1, x1, x1_proj, 'Camera 1'),
                                                (img2, x2, x2_proj, 'Camera 2')]):
        plt.subplot(1, 2, k + 1)
        plt.imshow(img, cmap='gray')
        plotResidual(x, x_proj, 'k-')
        plt.plot(x[0, :], x[1, :], 'bo', markersize=4, label='Observed')
        plt.plot(x_proj[0, :], x_proj[1, :], 'rx', markersize=6, label='Reprojected')
        plotNumberedImagePoints(x, 'r', 6)
        plt.title(f'{name} pose A: reprojection of the triangulated points')
        plt.legend()
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(outPutPath + '02_reprojection_poseA.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 3D reconstruction
    fig3D = plt.figure(figsize=(10, 8))
    ax = fig3D.add_subplot(111, projection='3d')
    drawRefSystem(ax, np.eye(4), '-', 'W')
    drawRefSystem(ax, T_wc1, '-', 'C1')
    drawRefSystem(ax, T_wc2, '-', 'C2')
    ax.scatter(X_w[0, :], X_w[1, :], X_w[2, :], marker='.', color='r', label='Triangulated (planes)')
    plotNumbered3DPoints(ax, X_w, 'r', 0.02)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title('3D reconstruction pose A (triangulation based on planes)')
    ax.legend()
    plt.savefig(outPutPath + '02_3d_reconstruction_poseA.png', dpi=150, bbox_inches='tight')
    plt.show()
