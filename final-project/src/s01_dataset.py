"""
s01_dataset.py - Step 1: load the dataset.

Loads the Kannala-Brandt calibration, the old image (Seq_027) and the
12 new images (Seq_035), and saves them in the format used in the labs.

Image convention for the whole project: index 0 is the old image,
indices 1..12 are newCol_1..newCol_12 (numeric order, not alphabetical).

Output: results/s01_dataset/
    K_c.txt          (3x3) intrinsic matrix
    D_k_array.txt    (4,)  Kannala-Brandt coefficients [k1, k2, k3, k4]
    imageSize.txt    (2,)  W H
    imageList.txt    one row per image: name set   (row 0 = old image)
    dataset.png      overview figure of the 13 images
"""
import re
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

import config as cfg

OUT_DIR = cfg.stepDir('s01_dataset')


# ======================================================================
# Calibration
# ======================================================================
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


# ======================================================================
# Outputs
# ======================================================================
def plotDataset(images, names, isOld, fileName):
    """Grid with the 13 images, old image first (red title)."""
    nCols = 5
    nRows = int(np.ceil(len(images) / nCols))
    fig, axs = plt.subplots(nRows, nCols, figsize=(3.2*nCols, 2.6*nRows))
    for ax in axs.ravel():
        ax.axis('off')
    for ax, img, name, old in zip(axs.ravel(), images, names, isOld):
        ax.imshow(img)
        ax.set_title(f'{name} ({"old" if old else "new"})', fontsize=9,
                     color='r' if old else 'k')
    fig.suptitle('Dataset: old image (Seq_027) and new images (Seq_035)')
    fig.tight_layout()
    fig.savefig(fileName, dpi=150)
    return fig


# ======================================================================
# Step
# ======================================================================
def run(show=False):
    t0 = time.perf_counter()

    K, D, size = loadCalibration()
    paths, isOld = listImages()
    names = [p.stem for p in paths]
    images = [loadImage(p) for p in paths]
    for name, img in zip(names, images):
        if (img.shape[1], img.shape[0]) != size:
            raise ValueError(f'{name}: size {img.shape[1]}x{img.shape[0]}, '
                             f'calibration says {size[0]}x{size[1]}')
    elapsed = time.perf_counter() - t0

    # ---- save (txt like the labs)
    np.savetxt(OUT_DIR / 'K_c.txt', K)
    np.savetxt(OUT_DIR / 'D_k_array.txt', D)
    np.savetxt(OUT_DIR / 'imageSize.txt', np.array(size), fmt='%d')
    np.savetxt(OUT_DIR / 'imageList.txt',
               np.column_stack([names, np.where(isOld, 'old', 'new')]), fmt='%s')

    # ---- summary
    print(f'Images: {isOld.sum()} old + {(~isOld).sum()} new, {size[0]}x{size[1]}')
    for i, (n, o) in enumerate(zip(names, isOld)):
        print(f'  [{i:2d}] {n:<12} {"old" if o else "new"}')
    print(f'K =\n{K}\nD = {D}')
    print(f'Step 1 done in {elapsed:.2f} s')

    plotDataset(images, names, isOld, OUT_DIR / 'dataset.png')
    if show:
        plt.show()
    plt.close('all')


def load():
    """Read the step 1 output (used by the next steps). Images are reloaded from data/."""
    K = np.loadtxt(OUT_DIR / 'K_c.txt')
    D = np.loadtxt(OUT_DIR / 'D_k_array.txt')
    size = tuple(int(s) for s in np.loadtxt(OUT_DIR / 'imageSize.txt', dtype=int))

    imageList = np.loadtxt(OUT_DIR / 'imageList.txt', dtype=str, ndmin=2)
    names = [str(n) for n in imageList[:, 0]]
    isOld = imageList[:, 1] == 'old'
    paths = [(cfg.OLD_DIR if o else cfg.NEW_DIR) / f'{n}.png' for n, o in zip(names, isOld)]

    return {'K': K, 'D': D, 'size': size,
            'names': names, 'isOld': isOld, 'paths': paths,
            'images': [loadImage(p) for p in paths]}


if __name__ == '__main__':
    run(show=True)
