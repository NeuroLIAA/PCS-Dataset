"""Reproduce the PCS figures from the restricted deposit, or run the open example."""

import argparse
from pathlib import Path
import json
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from analysis.summary import CONDITIONS, reliability, save_json
from figures.plots import (
    behavioural_figure,
    figure_task,
    global_figure,
    reliability_figure,
)
from image_characteristics.features import arrays
from image_characteristics.plot_maps import draw

ROOT = Path(__file__).resolve().parent


def read_index(root):
    # The PCS index accompanies the BIDS dataset, outside its derivatives.
    path = root.resolve().parent / "pcs_analysis/pcs_analysis_trials.tsv"
    legacy = root / "derivatives/pcs_analysis/pcs_analysis_trials.tsv"
    if legacy.is_file():
        if path.is_file() and path.read_bytes() != legacy.read_bytes():
            raise ValueError("Conflicting PCS indices; extract one release into a clean folder.")
        path = legacy
    b = pd.read_csv(path, sep="\t", dtype={"participant_id": str, "session": str})
    b = b.rename(
        columns={
            "participant_id": "participant",
            "response_time_s": "rt_seconds",
            "bids_trial_number": "trial_number",
        }
    )
    b["participant"] = b.participant.str.removeprefix("sub-")
    b["session"] = b.session.str.removeprefix("ses-")
    b["condition"] = b.target_present.map({1: CONDITIONS[0], 0: CONDITIONS[1]})
    assert b.condition.notna().all() and b.correct.isin([0, 1]).all()
    assert not b.duplicated(["participant", "scene"]).any()
    assert not b.duplicated(["participant", "session", "trial_number"]).any()
    assert (
        len(b),
        b.participant.nunique(),
        b.scene.nunique(),
        b.target_present.sum(),
    ) == (9176, 83, 189, 4951)
    return b


def read_events(root, b):
    """Join by subject, session and task trial, keeping the saved working eye."""
    frames = []
    wanted = [
        "pyxations_table",
        "pyx_phase",
        "pyx_trial_number",
        "pyx_eye",
        "pyx_duration",
        "pyx_xavg",
        "pyx_yavg",
        "pyx_ampdeg",
        "pyx_vpeak",
        "pyx_deg",
    ]
    for (subject, session), trials in b.groupby(["participant", "session"]):
        folder = (
            root
            / "derivatives/Pyxations"
            / ("sub-" + subject)
            / ("ses-" + session)
            / "beh"
        )
        paths = list(folder.glob("*eyelink_physioevents.tsv.gz"))
        if len(paths) != 1:
            raise ValueError(f"Expected one saved event table under {folder}")
        side = paths[0].with_suffix("").with_suffix(".json")
        columns = json.loads(side.read_bytes())["Columns"]
        e = pd.read_csv(
            paths[0],
            sep="\t",
            header=None,
            names=columns,
            usecols=wanted,
            na_values=["n/a"],
            keep_default_na=False,
        )
        e = e[e.pyx_phase.eq("search") & e.pyxations_table.isin(["fix", "sacc"])].copy()
        e["trial_number"] = pd.to_numeric(e.pyx_trial_number)
        e = e.merge(trials, on="trial_number", validate="many_to_one")
        assert e.groupby("trial_number").pyx_eye.nunique().le(1).all()
        frames.append(e)
    events = pd.concat(frames, ignore_index=True)
    for field in wanted[4:]:
        events[field] = pd.to_numeric(events[field], errors="coerce")
    fixes = events[events.pyxations_table.eq("fix")].rename(
        columns={"pyx_duration": "duration_ms"}
    )
    fixes["x"], fixes["y"] = fixes.pyx_xavg - 448, fixes.pyx_yavg - 156
    sacc = events[events.pyxations_table.eq("sacc")].rename(
        columns={"pyx_ampdeg": "ampDeg", "pyx_vpeak": "vPeak", "pyx_deg": "deg"}
    )
    return fixes, sacc


def event_coverage(trials, fix, sacc):
    """Count saved search events before plot filtering, including zero-event trials."""
    keys = ["participant", "session", "trial_number"]
    table = trials[keys + ["scene"]].set_index(keys, verify_integrity=True)
    for name, events in (("fixations", fix), ("saccades", sacc)):
        counts = events.groupby(keys).size()
        table[name] = counts.reindex(table.index, fill_value=0)
        if table[name].sum() != len(events):
            raise ValueError(f"Found {name} outside the retained trial index")
    table = table.reset_index().rename(
        columns={"participant": "participant_id", "trial_number": "bids_trial_number"}
    )
    table["participant_id"] = "sub-" + table["participant_id"]
    return table


def example(out):
    scene = ROOT / "examples/0039.jpg"
    draw(scene, ROOT / "examples/target_present_roi.csv", out)
    maps, summary = arrays(scene)
    assert len(summary) == 22 and all(np.isfinite(v).all() for v in maps.values())
    np.savez_compressed(out / "0039_maps.npz", **maps)
    save_json(out / "0039_features.json", summary)


def run(root, out):
    b = read_index(root)
    print("Behaviour and split-half analysis", flush=True)
    results = behavioural_figure(b, out, accuracy_dots=False)
    save_json(out / "figure_4_statistics.json", results)
    repeated, refs, summary = reliability(b, out)
    reliability_figure(out, repeated, refs, summary)
    print("Reading selected-eye event tables", flush=True)
    fix, sacc = read_events(root, b)
    coverage = event_coverage(b, fix, sacc)
    coverage.to_csv(out / "event_coverage.csv", index=False)
    print(
        f"Saved search events: {coverage.fixations.eq(0).sum()} trials without "
        f"fixations, {coverage.saccades.eq(0).sum()} without saccades, "
        f"{(coverage.fixations.eq(0) & coverage.saccades.eq(0)).sum()} without either."
    )
    task = figure_task(
        ROOT, fix, out, fade_low_density=True, output_stem="Figure_1_workshop"
    )
    save_json(out / "figure_1_summary.json", task)
    eye = global_figure(
        fix,
        sacc,
        out,
        None,
        histogram_style="no_outlines",
        output_stem="Figure_3_eye_movements",
    )
    save_json(out / "figure_3_summary.json", eye)
    assert (eye["fixation_events"], eye["saccade_events"]) == (164084, 165040)
    valid = fix[
        fix.duration_ms.gt(0)
        & np.isfinite(fix.duration_ms)
        & np.isfinite(fix.x)
        & np.isfinite(fix.y)
    ]
    counts = valid[valid.target_present.eq(1)].groupby(["participant", "scene"]).size()
    print(
        f"PCS TP trials with valid fixations: {len(counts)}, mean {counts.mean():.1f}, SD {counts.std():.1f}"
    )
    assert len(counts) == 4940
    print("Five figures generated.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--eye-tracking",
        type=Path,
        help="Extracted eye_tracking directory containing derivatives/",
    )
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    example(args.out)
    if args.eye_tracking:
        run(args.eye_tracking, args.out)
    else:
        print(
            "Generated Figure 2 and the example measurements. For all five figures pass --eye-tracking."
        )
