"""Compute the PCS spatial maps and 22 scalar descriptors."""

import hashlib
import io

import numpy as np
from PIL import Image
from scipy import ndimage, signal
from skimage.feature import hog
from skimage.filters import gabor_kernel

FREQUENCIES = (0.05, 0.10, 0.20)
ANGLES = (0, 45, 90, 135)
KERNELS = [
    (f, a, gabor_kernel(f, theta=np.deg2rad(a), bandwidth=1, n_stds=3))
    for f in FREQUENCIES
    for a in ANGLES
]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def arrays(source):
    with Image.open(source) as image:
        gray = (
            np.asarray(
                image.convert("L").resize((256, 192), Image.Resampling.BILINEAR),
                dtype=float,
            )
            / 255
        )
    lap = ndimage.laplace(gray, mode="reflect")
    blocks = hog(
        gray,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=False,
    )
    cells = np.zeros((6, 8, 9))
    count = np.zeros((6, 8, 1))
    for i, j in np.ndindex(blocks.shape[:2]):
        cells[i : i + 2, j : j + 2] += blocks[i, j]
        count[i : i + 2, j : j + 2] += 1
    result = {
        "laplacian_magnitude": abs(lap),
        "hog_cell_bins": cells / count,
        "hog_blocks": blocks,
    }
    summary = {"laplacian": float(np.log(lap.var() + 1e-12))}
    summary.update(
        {f"hog_{i}": float(x) for i, x in enumerate(blocks.mean(axis=(0, 1, 2, 3)))}
    )
    for f, a, k in KERNELS:
        h, w = k.shape
        pad = np.pad(gray, ((h // 2, h // 2), (w // 2, w // 2)), mode="symmetric")
        mag = abs(signal.fftconvolve(pad, k, mode="valid"))
        assert mag.shape == gray.shape
        name = f"gabor_f{f:.2f}_a{a}"
        result[name + "_magnitude"] = mag
        summary[name] = float(np.log(mag.mean() + 1e-12))
    assert all(np.isfinite(x).all() for x in result.values())
    return result, summary


def npz(values):
    stream = io.BytesIO()
    np.savez_compressed(stream, **values)
    return stream.getvalue()


def single(image, output):
    values, _ = arrays(image)
    output.write_bytes(npz(values))
