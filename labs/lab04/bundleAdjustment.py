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


if __name__ == '__main__':

    print("Bundle Adjustment...")