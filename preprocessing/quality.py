"""Table 2: reconstruct the QC sequence from pre-exclusion acquisition records.

Not needed for analysis of the retained BIDS cohort. Original unredacted
Pyxations sidecars and all acquisition trials are required for this audit.
"""

import argparse
from pathlib import Path
import re
import json
import hashlib

import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def session_quality(path):
    side_path = path.with_name(path.name.removesuffix(".tsv.gz") + ".json")
    side = json.loads(side_path.read_text(encoding="utf-8"))
    validations = {}
    for record in side["PyxationsCalibration"]["Records"]:
        line = record.get("line", "")
        if "ABORTED" in line:
            continue
        match = re.search(
            r"CAL VALIDATION.*?\b(LEFT|RIGHT)\b.*?ERROR\s+([\d.]+)\s+avg", line
        )
        if match:
            validations[int(record["Calib_index"]), match.group(1)] = float(
                match.group(2)
            )
    best = {}
    for (calib, eye), error in validations.items():
        best[calib] = min(best.get(calib, np.inf), error)
    event_path = path.with_name(
        path.name.replace("_physio.tsv.gz", "_physioevents.tsv.gz")
    )
    event_side = json.loads(
        event_path.with_name(
            event_path.name.removesuffix(".tsv.gz") + ".json"
        ).read_text()
    )
    events = pd.read_csv(
        event_path,
        sep="\t",
        header=None,
        names=event_side["Columns"],
        usecols=["pyxations_table", "pyx_tstart", "pyx_tend", "pyx_trial_number"],
        na_values=["n/a"],
        keep_default_na=False,
    )
    # The historical Trial object only received blinks assigned to that trial;
    # do not retroactively attach the many saved unassigned (-1) blink events.
    blinks = (
        events[events.pyxations_table.eq("blink") & events.pyx_trial_number.ge(0)][
            ["pyx_tstart", "pyx_tend"]
        ]
        .dropna()
        .to_numpy(float)
    )
    # Historical is_trial_bad summed nulls across all original sample columns
    # plus marked-bad samples; it was not a fraction of invalid gaze pairs.
    cols = side["Columns"]
    sums = {}
    for chunk in pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=side["Columns"],
        usecols=cols,
        na_values=["n/a"],
        keep_default_na=False,
        chunksize=200000,
    ):
        search = chunk[
            chunk.pyx_phase.eq("search") & chunk.pyx_trial_number.ge(0)
        ].copy()
        if search.empty:
            continue
        timestamps = np.rint(
            search.timestamp.to_numpy(float) * side["PyxationsTimeScale"]
            + side["PyxationsTimeOrigin"]
        ).astype(np.int64)
        outside_blinks = np.ones(len(search), dtype=bool)
        lo, hi = timestamps[0], timestamps[-1]
        for start, end in blinks[(blinks[:, 0] < hi) & (blinks[:, 1] > lo)]:
            left = np.searchsorted(timestamps, start, side="right")
            right = np.searchsorted(timestamps, end, side="left")
            outside_blinks[left:right] = False
        search["timestamp_abs"] = timestamps
        search["outside_blink"] = outside_blinks
        bad = search.pyx_bad.astype(str).str.lower().eq("true").to_numpy()
        null_count = search[cols].isna().sum(axis=1).to_numpy()
        search["invalid_outside_blink"] = (
            null_count + bad.astype(int)
        ) * outside_blinks
        for index, g in search.groupby("pyx_trial_number", sort=False):
            index = int(index)
            current = sums.setdefault(
                index,
                {
                    "samples": 0,
                    "invalid_samples": 0,
                    "calib": int(g.pyx_calib_index.iloc[0]),
                    "sample_first": int(g.timestamp_abs.iloc[0]),
                    "sample_last": int(g.timestamp_abs.iloc[-1]),
                },
            )
            current["samples"] += int(g.outside_blink.sum())
            current["invalid_samples"] += int(g.invalid_outside_blink.sum())
            current["sample_last"] = int(g.timestamp_abs.iloc[-1])
    subject = path.parents[2].name.removeprefix("sub-")
    session = path.parents[1].name
    records = []
    for row in side["PyxationsBehavioralEvents"]["Records"]:
        index = int(row["trial_number"])
        if index < 0:
            continue
        quality = sums.get(index)
        source_file = row.get("source_file", "")
        stamp = re.search(
            r"_(\d{4}-\d{2}-\d{2})_(\d{2})h(\d{2})\.(\d{2})\.(\d+)\.", source_file
        )
        assert stamp, source_file
        iso = f"{stamp[1]}T{stamp[2]}:{stamp[3]}:{stamp[4]}.{stamp[5]}"
        error = best.get(quality["calib"], np.nan) if quality else np.nan
        ratio = (
            quality["invalid_samples"] / quality["samples"]
            if quality and quality["samples"]
            else 1.0
        )
        records.append(
            {
                "participant": subject,
                "session": session,
                "trial_number": index,
                "scene": Path(row["stimulus"]).name,
                "source_target_present": int(row["target_present"]),
                "source_correct": int(row["correct_response"]),
                "source_was_answered": int(row["was_answered"]),
                "session_start_local": iso,
                "calibration_error_deg": error,
                "bad_sample_fraction": ratio,
                "quality_samples_outside_blinks": quality["samples"] if quality else 0,
                "search_sample_duration_seconds": (
                    quality["sample_last"] - quality["sample_first"]
                )
                / 1000
                if quality
                else np.nan,
                "calibration_pass": bool(np.isfinite(error) and error <= 0.5),
                "missing_gaze_pass": bool(ratio <= 0.1),
            }
        )
    return records, {
        "sample_path": path.as_posix(),
        "sample_sha256": sha(path),
        "sidecar_sha256": sha(side_path),
        "event_sha256": sha(event_path),
    }


def select(raw, quality):
    raw = raw.copy()
    raw["participant"] = raw.subject.str.removeprefix("sub-")
    raw["scene"] = (
        raw.trial_name.str.replace(chr(92), "/", regex=False).str.split("/").str[-1]
    )
    d = raw.merge(
        quality, on=["participant", "session", "scene"], validate="one_to_one"
    )
    assert len(d) == len(raw) == 12185 and (d.correct_trial == d.source_correct).all()
    # Compute the single-key check before removing any trial or session.
    answered = raw[raw.key_pressed.isin([0, 1])]
    keys = answered.groupby("participant").key_pressed.nunique()
    single = set(keys[keys == 1].index)

    def gaze(x):
        bad = x.groupby(["participant", "session"]).missing_gaze_pass.mean().lt(0.9)
        people = set(bad.groupby(level=0).mean().loc[lambda z: z.gt(0.1)].index)
        sessions = set(bad[bad].index)
        return pd.Series(
            [
                p not in people and (p, s) not in sessions
                for p, s in zip(x.participant, x.session)
            ],
            index=x.index,
        )

    trace = []
    for label, fn in [
        ("Calibration", lambda x: x.calibration_pass),
        ("Answered", lambda x: x.key_pressed.isin([0, 1])),
        ("Duration", lambda x: x.search_sample_duration_seconds.le(11)),
        ("Unrecovered cue", lambda x: x.scene.ne("0113.jpg")),
        ("Historical gaze quality", gaze),
        (
            "Session accuracy",
            lambda x: (
                x.groupby(["participant", "session"])
                .correct_trial.transform("mean")
                .ge(0.5)
            ),
        ),
        (
            "Pooled scene accuracy",
            lambda x: x.groupby("scene").correct_trial.transform("mean").ge(0.5),
        ),
    ]:
        old = len(d)
        d = d[fn(d)].copy()
        trace.append({"stage": label, "removed": old - len(d), "remaining": len(d)})

    before = len(d)
    d = d[~d.participant.isin(single)].copy()
    trace.append(
        dict(stage="Single response key", removed=before - len(d), remaining=len(d))
    )
    assert [r["remaining"] for r in trace] == [
        10986,
        10172,
        9725,
        9674,
        9485,
        9414,
        9221,
        9176,
    ]
    return d, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument(
        "quality",
        type=Path,
        help="Directory of original per-eye derivatives or trial_quality.csv",
    )
    args = parser.parse_args()
    if args.quality.is_dir():
        paths = sorted(args.quality.glob("sub-*/ses-*/beh/*eyelink_physio.tsv.gz"))
        assert len(paths) == 128
        q = pd.DataFrame(row for path in paths for row in session_quality(path)[0])
    else:
        q = pd.read_csv(args.quality, dtype={"participant": str})
    _, trace = select(pd.read_csv(args.responses), q)
    print(pd.DataFrame(trace).to_string(index=False))
