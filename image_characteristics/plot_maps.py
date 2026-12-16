"""Display intermediate PCS image-feature responses and the recorded TP ROI.

An optional NPZ contains numeric maps for the supplied image, not gaze or RT.
Run only on scenes available to you on authorised terms.
"""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, signal
from skimage.feature import hog
from skimage.filters import gabor_kernel


def maps(image):
    grey = (
        np.asarray(
            image.convert("L").resize((256, 192), Image.Resampling.BILINEAR),
            dtype=float,
        )
        / 255
    )
    laplace = ndimage.laplace(grey, mode="reflect")
    descriptor = hog(
        grey,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=False,
    )
    summed = np.zeros((6, 8, 9))
    counts = np.zeros((6, 8))
    for i, j in np.ndindex(descriptor.shape[:2]):
        summed[i : i + 2, j : j + 2] += descriptor[i, j]
        counts[i : i + 2, j : j + 2] += 1
    cells = summed / counts[:, :, None]
    kernel = gabor_kernel(0.10, theta=0, bandwidth=1, n_stds=3)
    h, w = kernel.shape
    padded = np.pad(grey, ((h // 2, h // 2), (w // 2, w // 2)), mode="symmetric")
    gabor = np.abs(signal.fftconvolve(padded, kernel, mode="valid"))
    assert laplace.shape == gabor.shape == grey.shape
    return {
        "laplacian_signed": laplace,
        "hog_cell_bins": cells,
        "gabor_f0_10_a0_magnitude": gabor,
    }


def draw(input_image, table, out, save_arrays=False):
    roi = pd.read_csv(table).loc[lambda x: x.scene.eq(input_image.name)].iloc[0]
    with Image.open(input_image) as src:
        im = src.convert("RGB").resize(
            (int(roi.image_width), int(roi.image_height)), Image.Resampling.LANCZOS
        )
        res = maps(src)
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.1), layout="constrained")
    ax = axes.flat[0]
    ax.imshow(im)
    ax.add_patch(
        Rectangle(
            (roi.target_left, roi.target_top),
            roi.target_width,
            roi.target_height,
            fill=False,
            ec="#ee352e",
            lw=1.2,
        )
    )
    ax.set_title("Scene and annotated TP target", fontsize=10)
    for ax, (mat, name) in zip(
        axes.flat[1:],
        [
            (abs(res["laplacian_signed"]), "Laplacian magnitude"),
            (res["hog_cell_bins"][:, :, 0], "HOG: first orientation bin"),
            (res["gabor_f0_10_a0_magnitude"], "Gabor: 0.10 cycles/pixel, 0°"),
        ],
    ):
        high = float(np.quantile(mat, 0.995))
        ax.imshow(
            mat,
            cmap="magma",
            vmin=0,
            vmax=high,
            interpolation="nearest",
            aspect=4 / 3 * mat.shape[0] / mat.shape[1],
        )
        ax.set_title(name, fontsize=10)
    for label, ax in zip("abcd", axes.flat):
        ax.text(
            -0.035, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=12
        )
        ax.axis("off")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"Figure_2_image_features.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    if save_arrays:
        np.savez_compressed(out / (input_image.stem + "_feature_maps.npz"), **res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("scene_targets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--save-arrays", action="store_true")
    a = p.parse_args()
    draw(a.image, a.scene_targets, a.out, a.save_arrays)
