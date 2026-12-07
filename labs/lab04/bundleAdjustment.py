#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 4
#
# Title: Bundle adjustment from two views (Exercise 2.1)
#
#####################################################################################
#####################################################################################
#
# Authors: Wilson Javier Almario, 962449
# Date: 1 December 2026
#          
#####################################################################################

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvLibrary import *
from plotGroundTruth import *

outPutPath = "output/"

def plot2DPoints(image1,image2,x1Data,x2Data,x1_proj_init,x2_proj_init,labelMessage,title):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    # Image 1
    if image1 is not None:
        axes[0].imshow(image1)
        h, w = image1.shape[:2]
        axes[0].set_xlim([0, w])
        axes[0].set_ylim([h, 0])  # Invert Y axis for image coordinates
    
    #plotResidual(x1Data, x1_proj_init, 'y-')
    for k in range(x1Data.shape[1]):
        axes[0].plot([x1Data[0, k], x1_proj_init[0, k]], [x1Data[1, k], x1_proj_init[1, k]], 'k-')
    axes[0].plot(x1Data[0, :], x1Data[1, :], 'rx', label='Observed', markersize=10, markeredgewidth=2)
    axes[0].plot(x1_proj_init[0, :], x1_proj_init[1, :], 'bo', 
                 label=labelMessage, markersize=8, fillstyle='none', markeredgewidth=2)
    axes[0].set_title('Image 1 - '+title, fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10, loc='upper right')
    axes[0].set_xlabel('X (pixels)')
    axes[0].set_ylabel('Y (pixels)')
    
    # Image 2
    if image2 is not None:
        axes[1].imshow(image2)
        h, w = image2.shape[:2]
        axes[1].set_xlim([0, w])
        axes[1].set_ylim([h, 0])  # Invert Y axis for image coordinates
    
    #plotResidual(x2Data, x2_proj_init, 'y-')
    for k in range(x2Data.shape[1]):
        axes[1].plot([x2Data[0, k], x2_proj_init[0, k]], [x2Data[1, k], x2_proj_init[1, k]], 'k-')
    axes[1].plot(x2Data[0, :], x2Data[1, :], 'rx', label='Observed', markersize=10, markeredgewidth=2)
    axes[1].plot(x2_proj_init[0, :], x2_proj_init[1, :], 'bo', 
                 label=labelMessage, markersize=8, fillstyle='none', markeredgewidth=2)
    axes[1].set_title('Image 2 - '+title, fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10, loc='upper right')
    axes[1].set_xlabel('X (pixels)')
    axes[1].set_ylabel('Y (pixels)')
    
    plt.tight_layout()
    plt.savefig(outPutPath + '02_residuals_initial.png', dpi=150, bbox_inches='tight')
    print("* Saved: 02_residuals_initial.png")
    #plt.show()
    plt.show(block=True)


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

if __name__ == '__main__':

    print("Bundle Adjustment...")

    # Load Groud truth
    Kc     = np.loadtxt(DATA_LAB + 'K_c.txt')
    T_w_c1 = np.loadtxt(DATA_LAB + 'T_w_c1.txt')
    T_w_c2 = np.loadtxt(DATA_LAB + 'T_w_c2.txt')
    T_w_c3 = np.loadtxt(DATA_LAB + 'T_w_c3.txt')
    F_21   = np.loadtxt(DATA_LAB + 'F_21.txt')
    #We need world relative to the camera
    T_c1_w = invert_transform(T_w_c1) 
    T_c2_w = invert_transform(T_w_c2)
    T_c3_w = invert_transform(T_w_c3)
    

    #Load Data:
    x1Data = np.loadtxt(DATA_LAB + 'x1Data.txt')
    x2Data = np.loadtxt(DATA_LAB + 'x2Data.txt')

    X_w = np.loadtxt(DATA_LAB + 'X_w.txt')

    # Load images
    image1 = cv2.imread(DATA_LAB + 'image1.png')
    image2 = cv2.imread(DATA_LAB + 'image2.png')  
    image3 = cv2.imread(DATA_LAB + 'image3.png')  

    print("STEP 1: Computing initial pose from Essential Matrix...")
    print("-" * 70)

    E = essentialFromFundamental(F_21,Kc,Kc)

    T_21_init, X1_init = recoverPoseFromEssential(E,Kc,Kc,x1Data,x2Data)

    print("STEP 2: Visualizing initial residuals...")
    print("-" * 70) 

    #Compute projection matrices:
    P1 = computeProjectionMatrix(Kc,T_c1_w)
    P2 = computeProjectionMatrix(Kc,T_c2_w)
    P3 = computeProjectionMatrix(Kc,T_c3_w)

    #compute projected points
    x1_init = projectPoints(P1,X_w)
    x2_init = projectPoints(P2,X_w)
    x3_init = projectPoints(P3,X_w)

    plot2DPoints(image1,image2,x1Data,x2Data,x1_init,x2_init,'Projected (initial)','Initial Residuals')

    #Bundle Adjustment
    
    print("\nSTEP 3: Running Bundle Adjustment...")
    print("-" * 70)

    ##In order to scale to ground truth in meters:
  
    # Relative pose c1 -> c2 (same convention as T_21_init): T_c2_c1 = T_c2_w @ T_w_c1
    T21_GT = T_c2_w @ T_w_c1 #T_21 = T_c2_c1 takes a point written in camera 1 coordinates and gives it in camera 2 coordinates.
    t21_GT = T21_GT[0:3, 3]
    normal_t12 = np.linalg.norm(t21_GT)  # baseline length (world units)
    print("baseline ||t21||:", normal_t12) # sanity check: should equal ||C1 - C2||
    print("camera centers distance:", np.linalg.norm(T_w_c1[0:3, 3] - T_w_c2[0:3, 3]))
    #######    
    
    T_21_opt, X1_opt, res_init, res_final = bundleAdjustment(
        x1Data, x2Data, Kc, T_21_init, X1_init, normal_t12
    )

    print("\nSTEP 4: Visualizing optimized residuals...")
    print("-" * 70)


    X1_opt_h = np.vstack((X1_opt, np.ones((1, X1_opt.shape[1]))))
    P1_opt = Kc @ np.eye(3, 4)               # camera 1 = reference [I | 0]
    P2_opt = Kc @ T_21_opt[:3, :]            # optimized pose [R_21 | t_21]
    #compute projected points optimized
    x1_opt = projectPoints(P1_opt, X1_opt_h)
    x2_opt = projectPoints(P2_opt, X1_opt_h)

    plot2DPoints(image1,image2,x1Data,x2Data,x1_opt,x2_opt,'Projected (Optimized)','Optimized Residuals')

    
    print("\nSTEP 5: 3D Visualization...")
    print("-" * 70)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Camera 1 (origin)
    T_1 = np.eye(4)
    drawRefSystem(ax, T_1, '-', 'C1')

    #The docstring of drawRefSystem says it takes T_w_c, 
    # "reference system C seen from W". 
    # In this plot the reference frame is camera 1, so it needs T_c1_c2. 
    T_12_init = np.linalg.inv(T_21_init)
    T_12_opt = np.linalg.inv(T_21_opt)
    #Scale of C2_init: 
    # T_21_init still has a unit-norm translation, 
    # because only the optimized result was scaled
    T_12_init_s = T_12_init.copy()
    T_12_init_s[:3, 3] *= normal_t12
    
    # Camera 2 (init)
    drawRefSystem(ax, T_12_init_s, '-', 'C2_init')    
    # Camera 2 (optimized)
    drawRefSystem(ax, T_12_opt, '--', 'C2_opt')


    
    # 3D points (optimized)
    ax.scatter(X1_opt[0, :], X1_opt[1, :], X1_opt[2, :], 
               c='blue', marker='o', label='Optimized points')
    
    # Ground truth for comparison (transform to camera 1 frame)
    T_12_GT = np.linalg.inv(T_w_c1) @ T_w_c2 # = T_c1_w @ T_w_c2 = T_c1_c2
    # Camera 2 (GT)
    drawRefSystem(ax, T_12_GT, '-', 'C2_GT')
    #T_12_GT: the inner indices match (w, w), so this is T_c1_c2, 
    # the pose of camera 2 seen from camera 1. 
    # That is exactly what drawRefSystem expects.

    X1_GT = np.linalg.inv(T_w_c1) @ X_w      # world → camera 1
    X1_GT = X1_GT[:3, :] / X1_GT[3, :]       # back to 3xN
    
    ax.scatter(X1_GT[0, :], X1_GT[1, :], X1_GT[2, :], 
               c='black', marker='^', alpha=0.5, label='Ground truth')
    
    # Initial points (from the essential matrix): scale from "baseline = 1" units to metres
    X1_init_s = X1_init * normal_t12
    ax.scatter(X1_init_s[0, :], X1_init_s[1, :], X1_init_s[2, :],
               c='red', marker='^', alpha=0.5, label='Initial points')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title('3D Reconstruction - Bundle Adjustment Result')
    
    plt.savefig(outPutPath + '02_3d_reconstruction.png', dpi=150, bbox_inches='tight')
    print("* Saved: 02_3d_reconstruction.png")
    plt.show()
    
    print("\n" + "=" * 70)
    print("BUNDLE ADJUSTMENT COMPLETED!")
    print("=" * 70)
    input()    