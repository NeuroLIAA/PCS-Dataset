"""Compare acquisition/event records and stimulus annotations, never model paths."""

from pathlib import Path
import argparse, hashlib, json, os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import laplace


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--datasets-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    paper = a.repo_root / "Papers/SD_figures_and_manuscript"
    root = a.datasets_root
    b = pd.read_csv(
        a.repo_root / "Papers/shared/data/pcs/cleaning_behavior_9221.csv",
        dtype={"participant": str, "scene": str},
    )
    raw = pd.read_csv(
        a.repo_root
        / "Datasets/youtube_detection/provenance/subset_lineage/rt_dataframe.csv",
        dtype={"subject": str},
    )
    raw["participant"] = raw.subject.str.removeprefix("sub-")
    raw["scene"] = (
        raw.trial_name.str.replace("\\", "/", regex=False).str.split("/").str[-1]
    )
    cues = b.merge(
        raw[["participant", "scene", "target"]],
        on=["participant", "scene"],
        validate="one_to_one",
    )
    cue_count = cues.target.str.split("/").str[-1].nunique()
    specs = [
        ("PCS", "youtube_detection"),
        ("COCO-Search18", "COCOSearch18"),
        ("People", "People"),
        ("Interiors", "Interiors"),
        ("Unrestricted", "Unrestricted"),
        ("HSEM (MSS 1)", "HSUBANOTT"),
    ]
    annotations = {}
    summary = []
    sizes = []
    details = []
    trials = []
    sources = []
    for label, name in specs:
        directory = root / name
        info = json.loads((directory / "dataset_info.json").read_text())
        props = json.loads((directory / "trials_properties.json").read_text())
        if name == "youtube_detection":
            props = [x for x in props if x["image"] in set(b.scene)]
        if name == "HSUBANOTT":
            props = [x for x in props if len(x.get("memory_set", [])) == 1]
        assert len({x["image"] for x in props}) == len(props)
        annotations[name] = {x["image"]: x for x in props}
        source = directory / "trials_properties.json"
        sources.append(
            {
                "path": str(source),
                "sha256": sha(source),
                "role": "Stimulus/target annotations only; no gaze processing fields used.",
            }
        )
        for prop in props:
            height, width = prop["image_height"], prop["image_width"]
            r, c = prop["target_matched_row"], prop["target_matched_column"]
            h, w = prop["target_height"], prop["target_width"]
            visible_h = max(0, min(height, r + h) - max(0, r))
            visible_w = max(0, min(width, c + w) - max(0, c))
            area = 100 * visible_h * visible_w / (height * width)
            assert np.isfinite(area) and 0 < area <= 100, (name, prop["image"])
            sizes.append(
                {
                    "dataset": label,
                    "scene": prop["image"],
                    "target_area_percent": area,
                    "bbox_clipped_to_image": bool(visible_h != h or visible_w != w),
                }
            )
            path = directory / info["images_dir"] / prop["image"]
            if not path.exists():
                continue
            with Image.open(path) as im:
                iw, ih = im.size
                scale = 256 / max(iw, ih)
                arr = (
                    np.asarray(
                        im.convert("L").resize(
                            (round(iw * scale), round(ih * scale)),
                            Image.Resampling.BILINEAR,
                        ),
                        dtype=float,
                    )
                    / 255
                )
            details.append(
                {
                    "dataset": label,
                    "scene": prop["image"],
                    "laplacian_variance": float(np.var(laplace(arr, mode="reflect"))),
                    "image_sha256": sha(path),
                }
            )

    def record(dataset, person, scene, times, x=None, y=None, correct=None, rt=None):
        times = np.atleast_1d(np.asarray(times, dtype=float)).ravel()
        valid = np.isfinite(times) & (times > 0)
        if x is not None:
            xx = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
            yy = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
            assert len(xx) == len(times) == len(yy), (dataset, person, scene)
            valid &= np.isfinite(xx) & np.isfinite(yy)
        trials.append(
            {
                "dataset": dataset,
                "participant": str(person),
                "scene": scene,
                "fixations": int(valid.sum()),
                "manual_correct": correct,
                "manual_rt_seconds": rt,
            }
        )

    f = pd.read_csv(
        paper / "figures/review_2026-11-20/fixation_events.csv.gz",
        dtype={"participant": str, "scene": str},
    )
    f = f[
        f.condition.eq("Target present")
        & np.isfinite(f.duration_ms)
        & f.duration_ms.gt(0)
        & np.isfinite(f.x)
        & np.isfinite(f.y)
    ]
    counts = f.groupby(["participant", "scene"]).size()
    for row in b[b.target_present.eq(1)].itertuples(index=False):
        trials.append(
            {
                "dataset": "PCS",
                "participant": row.participant,
                "scene": row.scene,
                "fixations": int(counts.get((row.participant, row.scene), 0)),
                "manual_correct": row.correct,
                "manual_rt_seconds": row.rt_seconds,
            }
        )
    path = root / "COCOSearch18/data_raw/coco_search18_fixations_TP_test.json"
    coco_rows = json.loads(path.read_text())
    mismatches = sum(
        len(row["X"]) != len(row["T"]) or len(row["Y"]) != len(row["T"])
        for row in coco_rows
    )
    sources.append(
        {
            "path": str(path),
            "sha256": sha(path),
            "role": "Not used for fixation counts: coordinate/duration lengths disagree.",
            "records": len(coco_rows),
            "length_mismatches": mismatches,
        }
    )
    cats = set()
    for row in coco_rows:
        if row["name"] not in annotations["COCOSearch18"]:
            continue
        cats.add(row["task"])
    people = set()
    for scene in annotations["People"]:
        path = root / "People/data_raw/eyeData" / (Path(scene).stem + ".mat")
        d = loadmat(path, simplify_cells=True)[path.stem]
        sources.append(
            {
                "path": str(path),
                "sha256": sha(path),
                "role": "Original full TP search event record.",
            }
        )
        assert d["target"] == "TP"
        for subj in d["subdata"]:
            people.add(subj["subName"])
            person = str(subj["subName"])
            xy = np.atleast_2d(subj["fixXY"])
            record(
                "People",
                person,
                scene,
                subj["fixDur"],
                xy[:, 0],
                xy[:, 1],
                str(subj["accuracy"]) == "correct",
                float(subj["RT"]) / 1000,
            )
    templates = set()
    for path in sorted((root / "Interiors/data_raw/sinfo_subj").glob("*.mat")):
        sources.append(
            {
                "path": str(path),
                "sha256": sha(path),
                "role": "Original recorded fixation events.",
            }
        )
        for row in loadmat(path, simplify_cells=True)["info_per_subj"]:
            if row["image_name"] not in annotations["Interiors"]:
                continue
            templates.add(row["target_name"])
            record(
                "Interiors",
                path.stem,
                row["image_name"],
                row["dur"],
                row["x"],
                row["y"],
                bool(row["target_found"]),
            )
    sequence = (
        np.asarray(
            loadmat(
                root / "Unrestricted/data_raw/naturaldesign_seq.mat",
                simplify_cells=True,
            )["seq"]
        ).ravel()
        % 240
    )
    sequence = np.where(sequence == 0, 240, sequence).astype(int)
    for path in sorted(
        (root / "Unrestricted/data_raw/ProcessScanpath_naturaldesign").glob("*.mat")
    ):
        if "_oracle" in path.name:
            continue
        sources.append(
            {
                "path": str(path),
                "sha256": sha(path),
                "role": "Original natural-image fixation record; first image presentation used.",
            }
        )
        d = loadmat(path, simplify_cells=True)["FixData"]
        seen = set()
        for index, image in enumerate(sequence):
            scene = f"img{image:03d}.jpg"
            if scene in seen:
                continue
            seen.add(scene)
            if scene not in annotations["Unrestricted"]:
                continue
            record(
                "Unrestricted",
                path.stem,
                scene,
                d["Fix_time"][index],
                d["Fix_posx"][index],
                d["Fix_posy"][index],
            )
    t = pd.DataFrame(trials)
    t.to_csv(out / "original_TP_trial_summaries.csv", index=False)
    sz = pd.DataFrame(sizes)
    sz.to_csv(out / "target_relative_size.csv", index=False)
    detail = pd.DataFrame(details)
    detail.to_csv(out / "image_detail.csv", index=False)
    hsem_tp = list(annotations["HSUBANOTT"].values())
    absent = json.loads((root / "HSUBANOTT/absent_trials_properties.json").read_text())
    hsem_cues = set(
        x
        for row in hsem_tp + absent
        if len(row.get("memory_set", [])) == 1
        for x in row["memory_set"]
    )
    variety = {
        "PCS": (cue_count, None, "Pictorial cues"),
        "COCO-Search18": (None, len(cats), "Category labels"),
        "People": (None, 1, "Person category"),
        "Interiors": (len(templates), None, "Exact picture templates"),
        "Unrestricted": (len(annotations["Unrestricted"]), None, "Picture exemplars"),
        "HSEM (MSS 1)": (len(hsem_cues), None, "One memorised picture"),
    }
    for label, name in specs:
        valid = t[t.dataset.eq(label) & t.fixations.gt(0)]
        z = sz[sz.dataset.eq(label)]
        im = detail[detail.dataset.eq(label)]
        ncue, ncategory, cue_type = variety[label]
        summary.append(
            {
                "dataset": label,
                "TP_annotation_scenes": len(annotations[name]),
                "observers_with_original_TP_events": int(valid.participant.nunique())
                if len(valid)
                else None,
                "reported_HSEM_participants": 44 if name == "HSUBANOTT" else None,
                "recorded_TP_trials": int((t.dataset == label).sum()),
                "TP_trials_with_fixations": len(valid),
                "mean_full_TP_fixations": float(valid.fixations.mean())
                if len(valid)
                else None,
                "sd_full_TP_fixations": float(valid.fixations.std(ddof=1))
                if len(valid) > 1
                else None,
                "cue_images": ncue,
                "semantic_categories": ncategory,
                "cue_type": cue_type,
                "target_area_mean_percent": float(z.target_area_percent.mean()),
                "target_area_sd_pp": float(z.target_area_percent.std(ddof=1)),
                "image_detail_median_x1000": float(
                    1000 * im.laplacian_variance.median()
                ),
                "raw_gaze_available": bool(len(valid)),
            }
        )
    s = pd.DataFrame(summary)
    s.to_csv(out / "resource_comparison.csv", index=False)
    (out / "input_sources.json").write_text(
        json.dumps(sources, indent=2) + "\n", encoding="utf-8"
    )
    (out / "analysis_protocol.json").write_text(
        json.dumps(
            {
                "scope": "Original event records and annotations only; no model-facing scanpaths are read.",
                "cohort": "Available TP scene annotations define common image coverage. All recorded response outcomes retained, where available. No target-found filter, merging or target-region truncation.",
                "fixations": "Count finite positive-duration events with finite X/Y coordinates; no minimum-duration threshold. Exclude zero-event trials from length mean, retain their coverage count.",
                "repeat_trials": "Unrestricted first exposure only, following the provided original trial sequence.",
                "target_size": "Visible bounding-box area divided by full image area, in percent; one annotated TP target per scene, clipped to image bounds if necessary. SD describes between-scene target-size variation, not SEM.",
                "target_variety": "Image-cue count and verified semantic-category count are separate fields. Uncoded categories are missing, not zero. PCS and HSEM cue-image counts include both conditions; other picture-cue counts cover the available TP scenes.",
                "limits": [
                    "HSEM original fixation records were not recovered in the inspected local source layout; do not substitute the model-facing data.",
                    f"COCO local nominally raw test file has {mismatches} of {len(coco_rows)} records with inconsistent coordinate/duration lengths; no fixation-count estimate is reported.",
                    "The COCO sample is the available TP test subset, not its complete original release.",
                    "Native detection and task-ending procedures differ across resources; these are descriptive comparisons.",
                    "Image Laplacian variance is a local-intensity-detail proxy, not a validated clutter or difficulty measure.",
                ],
                "new_event_detection": False,
                "canonical_data_modified": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(s.to_json(orient="records"), flush=True)


if __name__ == "__main__":
    main()
