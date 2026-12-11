#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 4
#
# Title: 3) Complete Pipeline - Bundle Adjustment (2 views) + PnP (camera 3)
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


if __name__ == '__main__':

    X1_opt = np.loadtxt(DATA_LAB + 'X1_opt.txt')
    x3Data = np.loadtxt(DATA_LAB + 'x3Data.txt')
    Kc     = np.loadtxt(DATA_LAB + 'K_c.txt')

    # ########################################
    # STEP 1: PnP for Camera 3
    # ########################################
    
    print("STEP 1: PnP Pose Estimation (camera 3)...")
    print("-" * 80)
    
    
    # Prepare data for PnP
    nPoints = X1_opt.shape[1]
    objectPoints = X1_opt.T  # Nx3
    imagePoints = np.ascontiguousarray(x3Data[0:2, :].T).reshape((nPoints, 1, 2))
    
    # Solve PnP
    retval, rvec, tvec = cv2.solvePnP(
        objectPoints,
        imagePoints,
        Kc,
        None,  # No distortion
        flags=cv2.SOLVEPNP_EPNP
    )

    if not retval:
        print("ERROR: PnP failed!")
        exit(1)

    # Convert to transformation matrix
    #R_31, _ = cv2.Rodrigues(rvec)
    R_31 = thetaToRotationMatrix(rvec.flatten())
    T_31 = assemble_transform(R_31, tvec) 
    
    print("* Camera 3 pose estimated")
    print(f"  Translation: {tvec.flatten()}")
    print()       


    # ########################################
    # STEP 2: Validate and visualize
    # ########################################
    
    print("STEP 2: Validation and Visualization...")
    print("-" * 80)
    
    # Project to camera 3
    X1_hom = np.vstack((X1_opt, np.ones((1, nPoints))))
    x3_proj = Kc @ T_31[:3, :] @ X1_hom
    x3_proj = x3_proj / x3_proj[2, :]
    
    # Compute error
    res_x = x3Data[0, :] - x3_proj[0, :]
    res_y = x3Data[1, :] - x3_proj[1, :]
    errors = np.sqrt(res_x**2 + res_y**2)
    rms_error = np.sqrt(np.mean(errors**2))
    
    print(f"Reprojection RMS error (camera 3): {rms_error:.4f} pixels")
    print()
    
    # Compare with ground truth
    T_w_c1 = np.loadtxt(DATA_LAB + 'T_w_c1.txt')
    T_w_c3 = np.loadtxt(DATA_LAB + 'T_w_c3.txt')
    X_w    = np.loadtxt(DATA_LAB + 'X_w.txt')

    # Same convention as T_31 = T_c3_c1 (points in camera 1 -> camera 3)
    T_31_GT = invert_transform(T_w_c3) @ T_w_c1
    t_error = np.linalg.norm(T_31[:3, 3] - T_31_GT[:3, 3])
    R_error = rotationError(T_31[:3, :3], T_31_GT[:3, :3])
    t_dir_error = translationDirectionError(T_31[:3, 3], T_31_GT[:3, 3])

    # Ground-truth points in camera 1 frame (same frame as X1_opt)
    X1_GT = invert_transform(T_w_c1) @ X_w
    X1_GT = X1_GT[:3, :] / X1_GT[3, :]
    X_mean, X_median, X_rmse = pointsError(X1_opt, X1_GT)

    print(f"Comparison with Ground Truth:")
    print(f"  Rotation error:              {R_error:.4f} deg")
    print(f"  Translation error:           {t_error:.6f} m")
    print(f"  Translation direction error: {t_dir_error:.4f} deg")
    print(f"  3D points error (mean/median/rmse): {X_mean:.4f} / {X_median:.4f} / {X_rmse:.4f} m")
    print()

    # ########################################
    # VISUALIZATION
    # ########################################
    T_21_opt = np.loadtxt(DATA_LAB + 'T_21_opt.txt')    # saved by bundleAdjustment.py
    T_w_c2   = np.loadtxt(DATA_LAB + 'T_w_c2.txt')
    image3   = cv2.imread(DATA_LAB + 'image3.png')

    # 1. Reprojection in image 3
    print("STEP 3: Visualizing reprojection in image 3...")
    print("-" * 80)

    plt.figure(figsize=(10, 8))
    if image3 is not None:
        plt.imshow(cv2.cvtColor(image3, cv2.COLOR_BGR2RGB))
        h, w = image3.shape[:2]
        plt.xlim([0, w])
        plt.ylim([h, 0])  # Invert Y axis for image coordinates
    for k in range(nPoints):
        plt.plot([x3Data[0, k], x3_proj[0, k]], [x3Data[1, k], x3_proj[1, k]], 'k-')
    plt.plot(x3Data[0, :], x3Data[1, :], 'rx', label='Observed', markersize=10, markeredgewidth=2)
    plt.plot(x3_proj[0, :], x3_proj[1, :], 'bo', label='Projected (PnP)',
             markersize=8, fillstyle='none', markeredgewidth=2)
    plt.title(f'Image 3 - PnP Residuals (RMS {rms_error:.2f} px)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='upper right')
    plt.xlabel('X (pixels)')
    plt.ylabel('Y (pixels)')
    plt.tight_layout()
    plt.savefig(outPutPath + '03_residuals_pnp_image3.png', dpi=150, bbox_inches='tight')
    print("* Saved: 03_residuals_pnp_image3.png")
    plt.show(block=True)

    # 2. 3D visualization with all 3 cameras (reference frame: camera 1)
    print("\nSTEP 4: 3D Visualization...")
    print("-" * 80)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # drawRefSystem expects the pose of each camera seen from camera 1 (T_c1_cX),
    # so the estimated T_21 / T_31 (T_cX_c1) must be inverted
    drawRefSystem(ax, np.eye(4), '-', 'C1')
    drawRefSystem(ax, invert_transform(T_21_opt), '--', 'C2_opt')
    drawRefSystem(ax, invert_transform(T_31), '--', 'C3_PnP')

    # Ground-truth cameras in camera 1 frame: T_c1_cX = T_c1_w @ T_w_cX
    T_c1_w = invert_transform(T_w_c1)
    drawRefSystem(ax, T_c1_w @ T_w_c2, '-', 'C2_GT')
    drawRefSystem(ax, T_c1_w @ T_w_c3, '-', 'C3_GT')

    # 3D points
    ax.scatter(X1_opt[0, :], X1_opt[1, :], X1_opt[2, :],
               c='blue', marker='o', label='Optimized points (BA)')
    ax.scatter(X1_GT[0, :], X1_GT[1, :], X1_GT[2, :],
               c='black', marker='^', alpha=0.5, label='Ground truth')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title('3D Reconstruction - BA (2 views) + PnP (camera 3)')

    plt.savefig(outPutPath + '03_3d_reconstruction_pnp.png', dpi=150, bbox_inches='tight')
    print("* Saved: 03_3d_reconstruction_pnp.png")
    plt.show()
