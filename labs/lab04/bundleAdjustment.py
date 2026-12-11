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
    # Export optimized 3D points (homogeneous 4xN, camera 1 frame, metres)
    np.savetxt(DATA_LAB + 'X1_opt.txt', X1_opt)
    print("* Saved: X1_opt.txt")
    np.savetxt(DATA_LAB + 'T_21_opt.txt', T_21_opt)
    print("* Saved: T_21_opt.txt")
    #input()    