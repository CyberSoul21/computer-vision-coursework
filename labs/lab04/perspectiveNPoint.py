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
    x3_proj = K_c @ T_31[:3, :] @ X1_hom
    x3_proj = x3_proj / x3_proj[2, :]
    
    # Compute error
    res_x = x3Data[0, :] - x3_proj[0, :]
    res_y = x3Data[1, :] - x3_proj[1, :]
    errors = np.sqrt(res_x**2 + res_y**2)
    rms_error = np.sqrt(np.mean(errors**2))
    
    print(f"Reprojection RMS error (camera 3): {rms_error:.4f} pixels")
    print()
    
    # Compare with ground truth
    T_31_GT = np.linalg.inv(T_wc1_GT) @ T_wc3_GT
    t_error = np.linalg.norm(T_31[:3, 3] - T_31_GT[:3, 3])

    X1_GT = np.linalg.inv(T_wc1_GT) @ X_w_GT
    X1_GT = X1_GT[:3, :] / X1_GT[3, :]
    
    print(f"Comparison with Ground Truth:")
    print(f"  Translation error: {t_error:.6f} units")
    print()
         