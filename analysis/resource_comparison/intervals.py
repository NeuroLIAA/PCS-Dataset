"""Table 1: clustered area intervals before the COCO test update."""

from pathlib import Path
import numpy as np
import pandas as pd
import sys


def main(folder):
    sizes = pd.read_csv(folder / "target_relative_size.csv")
    g = pd.read_csv(Path(__file__).parents[1] / "scene_groups.csv")
    mapping = dict(zip(g.scene, g.source_group))
    intervals = []
    rng = np.random.default_rng(20261127)
    for dataset, g in sizes.groupby("dataset", sort=False):
        g = g.copy()
        g["resampling_group"] = g.scene.map(mapping) if dataset == "PCS" else g.scene
        assert g.resampling_group.notna().all()
        parts = [
            x.target_area_percent.to_numpy()
            for _, x in g.groupby("resampling_group", sort=True)
        ]
        sums = np.array([x.sum() for x in parts])
        counts = np.array([len(x) for x in parts])
        draws = rng.integers(0, len(parts), size=(2000, len(parts)))
        values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        lower, upper = np.quantile(values, [0.025, 0.975])
        intervals.append(
            {
                "dataset": dataset,
                "mean_percent": g.target_area_percent.mean(),
                "sd_pp": g.target_area_percent.std(ddof=1),
                "lower_95": lower,
                "upper_95": upper,
                "bootstrap_groups": len(parts),
                "unit": "Source groups" if dataset == "PCS" else "Scenes",
            }
        )
    pd.DataFrame(intervals).to_csv(
        folder / "target_area_mean_intervals.csv", index=False
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
