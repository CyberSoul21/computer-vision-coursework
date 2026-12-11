#####################################################################################
#
# MRGCV Unizar - Computer vision - Laboratory 5
#
# Title: Kannala-Brandt projection and unprojection model (Exercise 3.1)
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

from cvLibrary import *


if __name__ == '__main__':

    np.set_printoptions(precision=4, linewidth=1024, suppress=True)

    K_1 = np.loadtxt(DATA_LAB + 'K_1.txt')
    D1_k = np.loadtxt(DATA_LAB + 'D1_k_array.txt')

    # Virtual 3D points (camera frame, homogeneous, one column per point)
    X = np.array([[ 3.0, -5.0,  1.0],
                  [ 2.0,  6.0,  5.0],
                  [10.0,  7.0, 14.0],
                  [ 1.0,  1.0,  1.0]])

    # Expected pixels given in the lab statement
    u_gt = np.array([[503.387,  267.9465, 441.0609],
                     [450.1594, 580.4671, 493.0671],
                     [  1.0,      1.0,      1.0   ]])

    # ########################################
    # PROJECTION: X -> u
    # ########################################
    print("PROJECTION TEST")
    print("-" * 80)
    u = kannalaBrandtProjection(X, K_1, D1_k)
    print("u (ours):\n", u)
    print("u (expected):\n", u_gt)
    errPix = np.linalg.norm(u[:2, :] - u_gt[:2, :], axis=0)
    print("Pixel error per point:", errPix)

    # ########################################
    # UNPROJECTION: u -> ray v
    # ########################################
    print("\nUNPROJECTION TEST")
    print("-" * 80)
    v = kannalaBrandtUnprojection(u_gt, K_1, D1_k)
    X_dir = X[:3, :] / np.linalg.norm(X[:3, :], axis=0)
    print("v (ours, unit rays):\n", v)
    print("X / ||X|| (expected):\n", X_dir)
    angErr = np.degrees(np.arccos(np.clip(np.sum(v * X_dir, axis=0), -1.0, 1.0)))
    print("Angular error per point [deg]:", angErr)

    # Round trip: project the recovered rays again
    u_back = kannalaBrandtProjection(v, K_1, D1_k)
    print("Round trip pixel error:", np.linalg.norm(u_back[:2, :] - u_gt[:2, :], axis=0))
