"""Recover COCO train/validation and HSEM original search events for Table 3.

No raw EDF conversion, event detection, model-path measurements or data edits.
"""

from pathlib import Path
import argparse, ast, hashlib, json, os, zipfile, platform

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd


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
    p.add_argument("--datasets-root", type=Path, required=True)
    p.add_argument("--hsem-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    base = a.paper / "analysis/review_2026-11-27/original_resources"
    rows = []
    areas = []
    sources = []
    cohort = []
    coverage = []
    archive = a.datasets_root / "COCOSearch18/data_raw/cocosearch_train_val.zip"
    z = zipfile.ZipFile(archive)
    sources.append(
        {
            "role": "Original COCO TP train/validation archive",
            "path": str(archive),
            "sha256": sha(archive),
        }
    )
    boxes = {}
    categories = set()
    scene_images = {}
    for part, member in [
        ("train", "data_raw/coco_search18_fixations_TP_train_split1.json"),
        ("validation", "data_raw/coco_search18_fixations_TP_validation_split1.json"),
    ]:
        contents = z.read(member)
        data = json.loads(contents)
        sources.append(
            {
                "archive_member": member,
                "sha256": hashlib.sha256(contents).hexdigest(),
                "records": len(data),
            }
        )
        for r in data:
            x = np.asarray(r["X"], float)
            y = np.asarray(r["Y"], float)
            t = np.asarray(r["T"], float)
            assert len(x) == len(y) == len(t) == r["length"]
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t > 0)
            key = (r["name"], r["task"])
            scene = "|".join(key)
            if key in boxes:
                assert boxes[key] == r["bbox"], key
            boxes[key] = r["bbox"]
            categories.add(r["task"])
            scene_images[scene] = r["name"]
            rows.append(
                {
                    "dataset": "COCO-Search18",
                    "participant": str(r["subject"]),
                    "scene": scene,
                    "split": part,
                    "fixations": int(valid.sum()),
                    "manual_correct": int(r["correct"]),
                    "manual_rt_seconds": float(r["RT"]) / 1000,
                }
            )
    for (image, task), box in boxes.items():
        x, y, w, h = box
        vw = max(0, min(1680, x + w) - max(0, x))
        vh = max(0, min(1050, y + h) - max(0, y))
        assert vw > 0 and vh > 0
        areas.append(
            {
                "dataset": "COCO-Search18",
                "scene": image + "|" + task,
                "source_group": image,
                "target_area_percent": 100 * vw * vh / (1680 * 1050),
                "image_width": 1680,
                "image_height": 1050,
            }
        )
    # Canonical file names identify the published 44-person membership only;
    # their converted fixation arrays and target-found flags are never read.
    canonical_subjects = {
        p.stem.removesuffix("_scanpaths").lower()
        for p in (a.datasets_root / "HSUBANOTT/human_scanpaths").glob("*.json")
    }
    assert len(canonical_subjects) == 44
    props = json.loads(
        (a.datasets_root / "HSUBANOTT/trials_properties.json").read_text()
    )
    selected = {r["image"] for r in props if len(r.get("memory_set", [])) == 1}
    assert len(selected) == 35
    participants_path = a.hsem_root / "UBAUON_dataset/participants.tsv"
    people = pd.read_csv(participants_path, sep="\t", dtype=str)
    people["canonical"] = people.old_subject_id.str.lower().map(
        lambda x: x if x.startswith("s") else "et_" + x
    )
    assert (
        set(people[people.canonical.isin(canonical_subjects)].canonical)
        == canonical_subjects
    )
    sources.append(
        {
            "role": "HSEM source participant map; only anonymised membership retained in output",
            "path": str(participants_path),
            "sha256": sha(participants_path),
        }
    )
    for person in people.itertuples(index=False):
        included = person.canonical in canonical_subjects
        cohort.append(
            {
                "participant": person.canonical,
                "derivative_subject": person.subject_id,
                "published_cohort": included,
            }
        )
        if not included:
            continue
        for session in sorted(
            (a.hsem_root / "UBAUON_dataset" / ("sub-" + person.subject_id)).glob(
                "ses-*"
            )
        ):
            behavior_paths = list((session / "behavioral").glob("*.csv"))
            assert len(behavior_paths) == 1
            path = behavior_paths[0]
            b = pd.read_csv(path)
            assert b.trial_number.is_unique
            b["scene"] = (
                b.stimulus.str.strip()
                .str.replace("\\", "/", regex=False)
                .str.split("/")
                .str[-1]
            )
            b["mss"] = b.memory_set.map(lambda x: len(ast.literal_eval(x)))
            b = b[b.target_present.eq(1) & b.mss.eq(1) & b.scene.isin(selected)].copy()
            assert not b.scene.duplicated().any(), (person.canonical, session.name)
            fixpath = (
                a.hsem_root
                / "UBAUON_dataset_derivatives"
                / session.relative_to(a.hsem_root / "UBAUON_dataset")
                / "eyelink_events/fix.feather"
            )
            f = pd.read_feather(fixpath)
            search = f[f.phase.eq("search") & f.trial_number.ge(0)]
            valid = search[
                np.isfinite(search.duration)
                & search.duration.gt(0)
                & np.isfinite(search.xAvg)
                & np.isfinite(search.yAvg)
            ]
            assert (search.tEnd >= search.tStart).all()
            counts = valid.groupby("trial_number").size()
            sources.extend(
                [
                    {
                        "role": "HSEM pre-model task table",
                        "path": str(path),
                        "sha256": sha(path),
                    },
                    {
                        "role": "HSEM saved full search-phase fixation events",
                        "path": str(fixpath),
                        "sha256": sha(fixpath),
                    },
                ]
            )
            for r in b.itertuples(index=False):
                rows.append(
                    {
                        "dataset": "HSEM (MSS 1)",
                        "participant": person.canonical,
                        "scene": r.scene,
                        "split": "published cohort",
                        "fixations": int(counts.get(r.trial_number, 0)),
                        "manual_correct": int(r.correct_response),
                        "manual_rt_seconds": None,
                    }
                )
            coverage.append(
                {
                    "participant": person.canonical,
                    "session": session.name,
                    "matched_TP_MSS1_trials": len(b),
                    "matched_with_events": int(b.trial_number.isin(counts.index).sum()),
                    "behavior_rows": len(pd.read_csv(path)),
                    "search_trials_in_event_table": search.trial_number.nunique(),
                }
            )
    t = pd.DataFrame(rows)
    assert not t.duplicated(["dataset", "participant", "scene"]).any()
    assert set(t[t.dataset.eq("HSEM (MSS 1)")].scene) == selected
    t.to_csv(out / "recovered_TP_trial_summaries.csv", index=False)
    pd.DataFrame(cohort).to_csv(out / "HSEM_cohort_membership.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "HSEM_event_coverage.csv", index=False)
    sz = pd.DataFrame(areas)
    sz.to_csv(out / "COCO_train_validation_target_sizes.csv", index=False)
    baseline = pd.read_csv(base / "resource_comparison.csv")
    baseline["record_source"] = "Original/saved search events and annotated TP scenes"
    baseline["unique_images"] = baseline.TP_annotation_scenes
    for name in ["COCO-Search18", "HSEM (MSS 1)"]:
        g = t[t.dataset.eq(name)]
        valid = g[g.fixations.gt(0)]
        mask = baseline.dataset.eq(name)
        baseline.loc[mask, "observers_with_original_TP_events"] = (
            valid.participant.nunique()
        )
        baseline.loc[mask, "recorded_TP_trials"] = len(g)
        baseline.loc[mask, "TP_trials_with_fixations"] = len(valid)
        baseline.loc[mask, "mean_full_TP_fixations"] = valid.fixations.mean()
        baseline.loc[mask, "sd_full_TP_fixations"] = valid.fixations.std(ddof=1)
        baseline.loc[mask, "raw_gaze_available"] = True
    mask = baseline.dataset.eq("COCO-Search18")
    baseline.loc[mask, "TP_annotation_scenes"] = len(boxes)
    baseline.loc[mask, "semantic_categories"] = len(categories)
    baseline.loc[mask, "unique_images"] = len({image for image, task in boxes})
    baseline.loc[mask, "target_area_mean_percent"] = sz.target_area_percent.mean()
    baseline.loc[mask, "target_area_sd_pp"] = sz.target_area_percent.std(ddof=1)
    baseline.loc[mask, "image_detail_median_x1000"] = np.nan
    baseline.loc[mask, "record_source"] = (
        "Original TP train and validation records; complete corresponding images unavailable locally"
    )
    baseline.to_csv(out / "resource_comparison.csv", index=False)
    # Retain all COCO tasks from an image together in target-size resampling.
    rng = np.random.default_rng(20261130)
    parts = [
        x.target_area_percent.to_numpy()
        for _, x in sz.groupby("source_group", sort=True)
    ]
    sums = np.array([x.sum() for x in parts])
    counts = np.array([len(x) for x in parts])
    draw = rng.integers(0, len(parts), size=(2000, len(parts)))
    lower, upper = np.quantile(
        sums[draw].sum(axis=1) / counts[draw].sum(axis=1), [0.025, 0.975]
    )
    intervals = pd.read_csv(base / "target_area_mean_intervals.csv")
    mask = intervals.dataset.eq("COCO-Search18")
    intervals.loc[
        mask,
        ["mean_percent", "sd_pp", "lower_95", "upper_95", "bootstrap_groups", "unit"],
    ] = [
        sz.target_area_percent.mean(),
        sz.target_area_percent.std(ddof=1),
        lower,
        upper,
        len(parts),
        "Image identities",
    ]
    intervals.to_csv(out / "target_area_mean_intervals.csv", index=False)
    dump(out / "input_sources.json", sources)
    dump(
        out / "recovery_protocol.json",
        {
            "state": "complete",
            "new_event_detection": False,
            "canonical_data_modified": False,
            "software": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "COCO": "24,880 original TP train/validation records; 2,489 scene-task pairs; 10 observers. X/Y/T and declared lengths checked per record. Image dimensions from the supplied original conversion script (1680 x 1050).",
            "COCO_image_detail": "Not substituted from the unrelated test subset. Full corresponding scene pixels are not available locally; leave detail unavailable.",
            "COCO_area_uncertainty": "2000 bootstrap resamples of image identities; different tasks for one image remain together.",
            "HSEM": "Published membership matched to 44 of 48 source participants by identifier, and 35 annotated TP MSS1 scenes. Fixation durations/coordinates counted from saved search-phase event tables, before model conversion; no success filtering or target truncation.",
            "HSEM_limits": [
                "Saved event tables are already detected and phase-labelled, not raw samples.",
                "Behavioural/event trial indices are supplied by the source preprocessing and retained; EDF re-detection and independent trial-onset reconstruction were not performed.",
                "Original native event detection differs across resources.",
            ],
            "cohort_identification": "Only filenames of the published converted HSEM records identify membership; no converted fixation arrays or outcomes contribute to any measurement.",
            "excluded_source_participants": int(
                (~people.canonical.isin(canonical_subjects)).sum()
            ),
        },
    )
    print(baseline.to_json(orient="records"), flush=True)


if __name__ == "__main__":
    main()
