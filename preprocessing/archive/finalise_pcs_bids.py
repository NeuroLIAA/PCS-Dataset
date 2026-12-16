"""Finalise the PCS re-export without changing recordings or trial tables.

Run with Python 3.13 and the Pyxations physioevents metadata fix.
Pass the raw re-export ZIP and a new ZIP filename; neither input is overwritten.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

from pyxations.bids import _physio_events_metadata

AUTHORS = ["Gonzalo Ruarte", "Matías Julián Ison", "Juan Esteban Kamienkowski"]
INDEX = "eye_tracking/derivatives/pcs_analysis/"
PYX = "eye_tracking/derivatives/Pyxations/"
TASK = {
    "TaskDescription": (
        "Visual search for a cued object in a natural scene. Different observers "
        "searched the same scene with target-present and target-absent cues."
    ),
    "Instructions": (
        "Search the scene for the cued object. Press the left arrow if it is "
        "absent and the right arrow if it is present."
    ),
    "StimulusPresentation": {"SoftwareName": "PsychoPy", "SoftwareVersion": "2022.2.5"},
}
NOTES = """# PCS eye tracking

The eye_tracking directory contains the raw BIDS dataset and the Pyxations
derivative. Keep the accompanying pcs_analysis directory beside eye_tracking.
Join pcs_analysis/pcs_analysis_trials.tsv to the task events using the
participant, session and trial number. Only trials with published_analysis=1
are included in this index. See pcs_analysis/README.md.

The original EyeLink EDF files were converted with EDF2ASC and the Pyxations
reader respecting START/END boundaries. The 124 sessions include ten left-only
and two right-only recordings. No gaps were interpolated. Raw gaze timestamps
and device event onsets use the tracker clock in milliseconds. Event durations
are in seconds. Task event onset is the search start in seconds from the first
sample of the session; duration is the interval between search messages.
Unpaired trailing search starts remain device messages only. Native files,
original identifiers and unredacted free-text messages are not distributed.
"""
DERIVATIVE_NOTES = """# PCS processed eye movements

Pyxations stores the previously processed, selected-eye recordings here.
The export preserves the event detection, eye choice, trial segmentation
and event durations used in the analysis. The selected eye can differ from
the set of eyes recorded by the device. Use the trial index in the separate
pcs_analysis folder to select the 9,176 analysed trials.
"""


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def finalise(source, destination):
    counts = Counter()
    partial = destination.with_suffix(".zip.partial")
    if destination.exists() or partial.exists():
        raise FileExistsError("Choose an unused output name")
    with ZipFile(source) as old, ZipFile(partial, "x") as new:
        for name in old.namelist():
            if name.startswith(INDEX) and name != INDEX + "pcs_analysis_trials.tsv":
                if name not in {INDEX + x for x in ("README.md", "dataset_description.json", ".bidsignore")}:
                    raise ValueError(name)
                if name == INDEX + "README.md":
                    new.writestr("pcs_analysis/README.md", old.read(name))
                continue
            if name == "eye_tracking/README.md":
                new.writestr(name, NOTES)
                continue
            if name in ("eye_tracking/dataset_description.json", PYX + "dataset_description.json"):
                meta = json.loads(old.read(name))
                meta["Authors"] = AUTHORS
                if name.startswith(PYX):
                    meta["Name"] = "Paired-Condition Scene (PCS) Dataset - processed eye movements"
                    meta["GeneratedBy"][0]["Description"] = (
                        "Storage migration preserving existing eye selection, event "
                        "detection, trial segmentation and event durations."
                    )
                new.writestr(name, encode(meta))
                continue
            if name.startswith("eye_tracking/sub-") and name.endswith("_physioevents.json"):
                meta = json.loads(old.read(name))
                prefix = Path(name).name.removesuffix("_physioevents.json")
                fixed = _physio_events_metadata(meta["Columns"], prefix)
                if fixed.get("TaskName") != "visualsearch" or any(k in fixed for k in ("onset", "duration")):
                    raise ValueError("Pyxations metadata correction missing")
                # Keep any acquisition-specific fields not supplied by the writer.
                for key in ("onset", "duration"):
                    meta.pop(key, None)
                meta.update(fixed)
                new.writestr(name, encode(meta))
                counts["device_sidecars"] += 1
                continue
            if name.startswith("eye_tracking/sub-") and name.endswith("_events.json"):
                meta = json.loads(old.read(name))
                meta.update(TASK)
                new.writestr(name, encode(meta))
                counts["task_sidecars"] += 1
                continue
            target = "pcs_analysis/pcs_analysis_trials.tsv" if name.startswith(INDEX) else name
            with old.open(name) as src, new.open(target, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, length=2 * 1024 * 1024)
            before, after = old.getinfo(name), new.getinfo(target)
            if (before.CRC, before.file_size) != (after.CRC, after.file_size):
                raise ValueError(name)
            if name.endswith((".tsv", ".tsv.gz")):
                counts["tables"] += 1
        if counts != {"device_sidecars": 236, "task_sidecars": 124, "tables": 847}:
            raise ValueError(counts)
        new.writestr(PYX + "README.md", DERIVATIVE_NOTES)
        new.writestr(PYX + "participants.json", encode({
            "Description": "Participants retained for the PCS eye-tracking analysis.",
            "participant_id": {"Description": "Participant label shared with the raw PCS recordings."}
        }))
        new.writestr("eye_tracking/code/finalise_pcs_bids.py", Path(__file__).read_bytes())
    partial.rename(destination)
    with destination.open("rb") as stream:
        print(destination.name, hashlib.file_digest(stream, "sha256").hexdigest(), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    finalise(args.source, args.destination)
