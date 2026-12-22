"""Load RGB images in numeric order, old image first, and check calibration."""
import re

import cv2
import numpy as np
from PIL import Image

import config as cfg
import plotUtils as pu

OUT_DIR = cfg.stepDir('s01_dataset')


def loadCalibration(path=cfg.CALIB_FILE):
    """
    Read the Kannala-Brandt calibration (ORB-SLAM yaml format).
     -output:
         K: (3x3) intrinsic matrix.
         D: (4,) distortion coefficients [k1, k2, k3, k4].
         size: (W, H) image size in pixels.
    """
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(path)
    get = lambda key: fs.getNode(key).real()

    camType = fs.getNode('Camera.type').string()
    if camType != 'KannalaBrandt8':
        raise ValueError(f'Expected a KannalaBrandt8 camera, got {camType}')

    K = np.array([[get('Camera.fx'), 0.0,              get('Camera.cx')],
                  [0.0,              get('Camera.fy'), get('Camera.cy')],
                  [0.0,              0.0,              1.0]])
    D = np.array([get('Camera.k1'), get('Camera.k2'), get('Camera.k3'), get('Camera.k4')])
    size = (int(get('Camera.width')), int(get('Camera.height')))
    fs.release()
    return K, D, size


# ======================================================================
# Images
# ======================================================================
def imageNumber(path):
    """newCol_10.png -> 10 (numeric sort, so 2 comes before 10)."""
    return int(re.search(r'_(\d+)$', path.stem).group(1))


def listImages():
    """Old image(s) first, then the new ones in numeric order."""
    old = sorted(cfg.OLD_DIR.glob('*.png'), key=imageNumber)
    new = sorted(cfg.NEW_DIR.glob('*.png'), key=imageNumber)
    isOld = np.array([True] * len(old) + [False] * len(new))
    return old + new, isOld


def loadImage(path):
    """RGB uint8 image (H x W x 3)."""
    return np.asarray(Image.open(path).convert('RGB'))


def run(show=False):
    K, D, size = loadCalibration()
    paths, isOld = listImages()
    names = [p.stem for p in paths]
    if isOld.sum() != 1 or len(paths) < 3:
        raise ValueError('Expected one old image and at least two new images.')
    images = [loadImage(p) for p in paths]
    for name, img in zip(names, images):
        if (img.shape[1], img.shape[0]) != size:
            raise ValueError(f'{name}: size {img.shape[1]}x{img.shape[0]}, '
                             f'calibration says {size[0]}x{size[1]}')

    # Save the arrays in the lab text format.
    np.savetxt(OUT_DIR / 'K_c.txt', K)
    np.savetxt(OUT_DIR / 'D_k_array.txt', D)
    np.savetxt(OUT_DIR / 'imageSize.txt', np.array(size), fmt='%d')
    np.savetxt(OUT_DIR / 'imageList.txt',
               np.column_stack([names, np.where(isOld, 'old', 'new')]), fmt='%s')

    print(f'Images: {isOld.sum()} old + {(~isOld).sum()} new, {size[0]}x{size[1]}')
    pu.plotDataset(images, names, isOld, OUT_DIR / 'dataset.png')
    pu.finish(show)


def imageList():
    return np.loadtxt(OUT_DIR / 'imageList.txt', dtype=str, ndmin=2)


def load(withImages=True):
    """Read metadata without decoding every PNG when only calibration is needed."""
    rows = imageList()
    names = rows[:, 0].tolist()
    isOld = rows[:, 1] == 'old'
    paths = [(cfg.OLD_DIR if old else cfg.NEW_DIR) / f'{name}.png'
             for name, old in zip(names, isOld)]
    data = {'K': np.loadtxt(OUT_DIR / 'K_c.txt'),
            'D': np.loadtxt(OUT_DIR / 'D_k_array.txt'),
            'size': tuple(np.loadtxt(OUT_DIR / 'imageSize.txt', dtype=int)),
            'names': names, 'isOld': isOld, 'paths': paths}
    if withImages:
        data['images'] = [loadImage(p) for p in paths]
    return data


if __name__ == '__main__':
    run(show=True)
