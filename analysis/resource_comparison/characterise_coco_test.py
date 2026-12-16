"""Characterise the available ViSioNS COCO TP test source, without T alignment.

Keep all response outcomes; count finite paired X/Y locations in the supplied
preprocessed source. Never replace source data or describe these as full raw
human searches. Different target-task copies of one image share image weight.
"""

from pathlib import Path
import argparse, hashlib, json, os, platform

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import laplace


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, x):
    p.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paper", type=Path, required=True)
    p.add_argument("--coco-root", type=Path, required=True)
    p.add_argument("--public-reference", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    local = a.coco_root / "data_raw/coco_search18_fixations_TP_test.json"
    records = json.loads(local.read_text())
    reference = json.loads(a.public_reference.read_text())
    key = lambda r: (r["subject"], r["name"], r["task"])
    original = {key(r): r for r in records}
    public = {key(r): r for r in reference}
    assert set(original) == set(public) and len(original) == len(records) == 6118
    assert all(original[k]["T"] == public[k]["T"] for k in original)
    assert all(
        np.allclose(
            np.asarray(public[k]["X"]) * 1680 / 512, original[k]["X"], rtol=0, atol=0.22
        )
        and np.allclose(
            np.asarray(public[k]["Y"]) * 1050 / 320, original[k]["Y"], rtol=0, atol=0.22
        )
        for k in original
    )
    props_path = a.coco_root / "trials_properties.json"
    props = json.loads(props_path.read_text())
    # The published conversion adds to the first digit when copying a scene for
    # another task. Original COCO IDs in this source have a leading zero.
    assert all(r["name"].startswith("0") for r in records)
    mapping = {("0" + r["image"][1:], r["target_object"]): r for r in props}
    assert len(mapping) == len(props) == 612
    tasks = {(r["name"], r["task"]) for r in records}
    assert tasks == set(mapping)
    trials = []
    boxes = {}
    mismatches = 0
    for r in records:
        x = np.asarray(r["X"], float)
        y = np.asarray(r["Y"], float)
        assert len(x) == len(y) == r["length"]
        valid = np.isfinite(x) & np.isfinite(y)
        mismatches += len(x) != len(r["T"])
        task = (r["name"], r["task"])
        prop = mapping[task]
        bx, by, bw, bh = r["bbox"]
        assert np.allclose(
            [by, bx, bh, bw],
            [
                prop["target_matched_row"],
                prop["target_matched_column"],
                prop["target_height"],
                prop["target_width"],
            ],
        )
        if task in boxes:
            assert boxes[task] == r["bbox"]
        boxes[task] = r["bbox"]
        trials.append(
            {
                "participant": str(r["subject"]),
                "source_image": r["name"],
                "target_category": r["task"],
                "prepared_image": prop["image"],
                "coordinate_count": int(valid.sum()),
                "manual_correct": r["correct"],
                "declared_coordinate_count": r["length"],
                "duration_array_length": len(r["T"]),
                "durations_aligned": len(x) == len(r["T"]),
            }
        )
    t = pd.DataFrame(trials)
    assert not t.duplicated(["participant", "source_image", "target_category"]).any()
    t.to_csv(out / "coco_test_trial_summaries.csv", index=False)
    images = {}
    aliases = []
    areas = []
    for task, box in sorted(boxes.items()):
        name, category = task
        prop = mapping[task]
        path = a.coco_root / "images" / prop["image"]
        assert path.is_file()
        digest = sha(path)
        aliases.append(
            {
                "source_image": name,
                "target_category": category,
                "prepared_image": prop["image"],
                "image_sha256": digest,
            }
        )
        if name in images:
            assert digest == images[name]["image_sha256"], (
                "Task aliases differ in image bytes."
            )
        else:
            with Image.open(path) as im:
                width, height = im.size
                scale = 256 / max(width, height)
                array = (
                    np.asarray(
                        im.convert("L").resize(
                            (round(width * scale), round(height * scale)),
                            Image.Resampling.BILINEAR,
                        ),
                        dtype=float,
                    )
                    / 255
                )
            images[name] = {
                "source_image": name,
                "prepared_image": prop["image"],
                "image_sha256": digest,
                "laplacian_variance": float(np.var(laplace(array, mode="reflect"))),
            }
        x, y, w, h = box
        width = prop["image_width"]
        height = prop["image_height"]
        area = (
            100
            * max(0, min(width, x + w) - max(0, x))
            * max(0, min(height, y + h) - max(0, y))
            / (width * height)
        )
        areas.append(
            {
                "source_image": name,
                "target_category": category,
                "target_area_percent": area,
            }
        )
    im = pd.DataFrame(images.values())
    im.to_csv(out / "coco_test_image_detail.csv", index=False)
    pd.DataFrame(aliases).to_csv(out / "coco_test_image_aliases.csv", index=False)
    area = pd.DataFrame(areas)
    area.to_csv(out / "coco_test_target_sizes.csv", index=False)
    assert len(im) == 586 and len(areas) == 612
    rng = np.random.default_rng(20261201)
    parts = [
        g.target_area_percent.to_numpy()
        for _, g in area.groupby("source_image", sort=True)
    ]
    sums = np.array([x.sum() for x in parts])
    counts = np.array([len(x) for x in parts])
    draws = rng.integers(0, len(parts), size=(2000, len(parts)))
    lower, upper = np.quantile(
        sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]
    )
    valid = t[t.coordinate_count.gt(0)]
    result = {
        "source_partition": "TP test",
        "records": len(t),
        "records_with_coordinates": len(valid),
        "observers": t.participant.nunique(),
        "source_images": len(im),
        "scene_target_tasks": len(area),
        "prepared_image_files": len(props),
        "mean_preprocessed_coordinate_count": float(valid.coordinate_count.mean()),
        "sd_preprocessed_coordinate_count": float(valid.coordinate_count.std(ddof=1)),
        "target_area_mean_percent": float(area.target_area_percent.mean()),
        "target_area_sd_pp": float(area.target_area_percent.std(ddof=1)),
        "target_area_lower_95": float(lower),
        "target_area_upper_95": float(upper),
        "image_detail_median_x1000": float(im.laplacian_variance.median() * 1000),
        "coordinate_duration_length_mismatches": int(mismatches),
        "durations_used_for_counts_or_RT": False,
        "source_data_modified": False,
        "weighting": "One weight per original image for detail; one weight per scene-target task for target area; one weight per recorded trial for coordinate counts.",
        "source_sha256": sha(local),
        "annotation_sha256": sha(props_path),
        "public_reference_sha256": sha(a.public_reference),
        "public_reference_repository": "https://github.com/cvlab-stonybrook/Gazeformer",
        "public_reference_file": "https://drive.google.com/file/d/1f5aGlYSjDU4-oubcYiZvKSXmiu2J-QF5/view",
        "public_reference_check": "All 6118 record keys and T arrays agree; X/Y agree after 1680/512 and 1050/320 scaling within .22 original pixels for decimal rounding.",
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "interpretation": "These are the available preprocessed test coordinate sequences, not verified full original search trajectories. No added target truncation, collapse, success filter, or T-to-coordinate pairing.",
    }
    dump(out / "coco_test_summary.json", result)
    # Keep every other dataset value from the adopted comparison unchanged.
    base = a.paper / "analysis/review_2026-12-01/resource_recovery"
    table = pd.read_csv(base / "resource_comparison.csv")
    mask = table.dataset.eq("COCO-Search18")
    table = table.rename(
        columns={
            "mean_full_TP_fixations": "mean_available_sequence_count",
            "sd_full_TP_fixations": "sd_available_sequence_count",
            "observers_with_original_TP_events": "observers_in_available_records",
            "raw_gaze_available": "gaze_records_available",
        }
    )
    table.loc[
        mask,
        [
            "TP_annotation_scenes",
            "unique_images",
            "recorded_TP_trials",
            "TP_trials_with_fixations",
            "mean_available_sequence_count",
            "sd_available_sequence_count",
            "target_area_mean_percent",
            "target_area_sd_pp",
            "image_detail_median_x1000",
            "record_source",
        ],
    ] = [
        len(area),
        len(im),
        len(t),
        len(valid),
        result["mean_preprocessed_coordinate_count"],
        result["sd_preprocessed_coordinate_count"],
        result["target_area_mean_percent"],
        result["target_area_sd_pp"],
        result["image_detail_median_x1000"],
        "Available preprocessed TP test coordinate sequences and matching ViSioNS prepared image files; T not paired to X/Y.",
    ]
    table.to_csv(out / "resource_comparison.csv", index=False)
    ci = pd.read_csv(base / "target_area_mean_intervals.csv")
    mask = ci.dataset.eq("COCO-Search18")
    ci.loc[
        mask,
        ["mean_percent", "sd_pp", "lower_95", "upper_95", "bootstrap_groups", "unit"],
    ] = [
        result["target_area_mean_percent"],
        result["target_area_sd_pp"],
        lower,
        upper,
        len(im),
        "Source image identities",
    ]
    ci.to_csv(out / "target_area_mean_intervals.csv", index=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
