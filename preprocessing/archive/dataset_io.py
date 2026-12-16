"""Shared readers for the compressed Pyxations 0.4 dataset used by notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from pyxations import BIDSDerivativeExport
from pyxations.tables import read_tsv, write_tsv

REPO = Path(__file__).resolve().parent
DATASET_PATH = REPO / "youtube_detection_dataset"
DERIVATIVES_PATH = REPO / "youtube_detection_dataset_derivatives"


def ensure_dataset(dataset_path=DATASET_PATH):
    """Return prepared paths without regenerating or overwriting research data."""
    raw = Path(dataset_path)
    derivatives = raw.with_name(raw.name + "_derivatives")
    if not (raw / "dataset_description.json").exists() or not next(
        derivatives.glob("sub-*/ses-*/beh/*_physio.tsv.gz"), None
    ):
        raise FileNotFoundError(
            "The compressed dataset has not been prepared. See the migration steps in README.md."
        )
    return raw, derivatives


def session_paths(dataset_path=DATASET_PATH):
    raw, derivatives = ensure_dataset(dataset_path)
    for session in sorted(derivatives.glob("sub-*/ses-*")):
        if session.is_dir():
            yield raw / session.relative_to(derivatives), session


def read_session(raw_session, derivative_session):
    tables = BIDSDerivativeExport().read_session(derivative_session, "eyelink")
    # Read current behavior from raw BIDS; it may have been edited after export.
    paths = sorted((Path(raw_session) / "beh").glob("*_events.tsv"))
    if not paths:
        raise FileNotFoundError(f"No task events in {raw_session}")
    tables.behavioral_events = pl.concat(
        [read_tsv(path, has_header=True) for path in paths], how="diagonal_relaxed"
    )
    return tables


def remove_bad_search_trials(exp, threshold=0.1):
    """Keep the notebooks' trial-only exclusion policy with the newer API."""
    return exp.remove_bad_trials_and_sessions(
        "search", trial_nan_threshold=threshold, session_bad_trial_threshold=1.0
    )


def percentage_seen_of_image(fixations, fixation_size=32, image_width=1280, image_height=1024):
    """Reproduce the original coverage metric using one boolean image per trial.

    The historical coordinate convention and image dimensions are intentionally
    retained so that upgrading storage does not change existing results.
    """
    if fixations.empty:
        return np.empty(0)
    result = np.zeros(int(fixations["trial_number"].max()) + 1)
    for trial, rows in fixations.groupby("trial_number", sort=False):
        coverage = np.zeros((image_height, image_width), dtype=bool)
        for x, y in rows[["xAvg", "yAvg"]].itertuples(index=False, name=None):
            x, y = int(x), int(y)
            x0, x1 = max(0, x - fixation_size), min(image_height, x + fixation_size)
            y0, y1 = max(0, y - fixation_size), min(image_width, y + fixation_size)
            if x1 > x0 and y1 > y0:
                coverage[x0:x1, y0:y1] = True
        result[int(trial)] = coverage.mean()
    return result


def confidence_from_log(path):
    """Retain the historical confidence-to-trial alignment used by this study."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    value = None
    confidence = []
    for line in lines:
        if "slider: markerPos" in line:
            text = line.split("markerPos = ")[-1].strip()
            value = float(text) if text != "None" else None
        if "New trial" in line or line == lines[-1]:
            confidence.append(value)
    return confidence


def build_rt_dataframe(dataset_path=DATASET_PATH):
    """Build the existing RT CSV schema from BIDS behavior and derivatives."""
    raw = Path(dataset_path)
    frames = []
    for raw_session, derivative_session in session_paths(raw):
        tables = read_session(raw_session, derivative_session)
        messages = tables.messages.to_pandas()
        fixations = tables.fixations.filter(pl.col("trial_number") >= 0).to_pandas()
        behavior = tables.behavioral_events.to_pandas().set_index("trial_number")
        starts = messages.loc[messages.message.str.contains("beginning_of_stimuli"), "timestamp"].to_numpy(dtype=int)
        ends = messages.loc[messages.message.str.contains("end_of_stimuli"), "timestamp"].to_numpy(dtype=int)
        if len(starts) < len(ends):
            raise ValueError(f"Missing trial starts in {raw_session}")
        count = len(ends)
        if not count:
            continue
        trials = np.arange(count)
        if not set(trials).issubset(behavior.index):
            raise ValueError(f"Missing behavioral rows in {raw_session}")
        behavior = behavior.loc[trials]
        presses = messages.loc[messages.message.str.contains("pressed_key_name"), "message"]
        keys = presses.str.split("pressed_key_name:").str[1].map({"left": 0.0, "right": 1.0, "[]": -1.0})
        keys = keys.iloc[:count].reset_index(drop=True).reindex(range(count))
        coverage = percentage_seen_of_image(fixations)
        coverage = np.pad(coverage, (0, max(0, count - len(coverage))))[:count]
        lengths = fixations.groupby("trial_number").size().reindex(trials, fill_value=0).to_numpy(dtype=float)
        source_file = str(behavior["source_file"].iloc[0])
        log = raw / "sourcedata" / Path(source_file).with_suffix(".log").name
        confidence = pd.Series(confidence_from_log(log), dtype=float).reindex(range(count))
        frame = pd.DataFrame({
            "subject": raw_session.parent.name,
            "trial_name": "stimuli/" + behavior.stimulus.to_numpy(),
            "rt": (ends - starts[:count]) / 1000,
            "correct_trial": behavior.correct_response.to_numpy(),
            "trial_index": trials + 1,
            "scanpath_length": lengths,
            "percentage_seen": coverage,
            "session": raw_session.name,
            "target_present": behavior.target_present.to_numpy(),
            "target": "targets/" + behavior.target.to_numpy(),
            "key_pressed": keys.to_numpy(),
            "confidence": confidence.to_numpy(),
        })
        frames.append(frame)
    if not frames:
        raise ValueError(f"No completed trials in {raw}")
    return pd.concat(frames, ignore_index=True)


def write_behavior_events(full_behavior, dataset_path=DATASET_PATH):
    """Update task-event tables while retaining their BIDS timing/source fields."""
    updates = []
    for raw_session, _ in session_paths(dataset_path):
        rows = full_behavior.loc[
            (full_behavior.subject == raw_session.parent.name)
            & (full_behavior.session == raw_session.name)
        ].drop(columns=["subject", "session"])
        if rows.empty or rows.trial_number.duplicated().any():
            raise ValueError(f"Missing or duplicate behavioral rows for {raw_session}")
        paths = list((raw_session / "beh").glob("*_events.tsv"))
        if len(paths) != 1:
            raise ValueError(f"Expected one task-event table for {raw_session}")
        existing = read_tsv(paths[0], has_header=True)
        replacement = pl.from_pandas(rows)
        retained = [c for c in existing.columns if c not in replacement.columns or c == "trial_number"]
        updated = replacement.join(existing.select(retained), on="trial_number", how="left")
        updated = updated.select("onset", "duration", *[c for c in updated.columns if c not in {"onset", "duration"}])
        updates.append((paths[0], updated))
    for path, frame in updates:
        write_tsv(path, frame, include_header=True, compressed=False)
