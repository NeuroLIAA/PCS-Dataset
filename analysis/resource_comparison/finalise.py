"""Apply the publication cohort to the native TP fixation counts in Table 1."""

from pathlib import Path
import pandas as pd
import sys


def main(fixed, trials, index, dest):
    b = pd.read_csv(index, sep=chr(9))
    b["participant"] = b.participant_id.str.removeprefix("sub-")
    x = pd.read_csv(fixed)
    tp = b[b.target_present.eq(1)][["participant", "scene"]]
    mask = x.dataset.eq("PCS")
    old_trials = pd.read_csv(trials, dtype={"participant": str})
    old_trials = old_trials[old_trials.dataset.eq("PCS")]
    # Preserve the original cross-resource comparison's definition of a fixation.
    orig_filtered = old_trials.merge(
        tp, on=["participant", "scene"], validate="one_to_one"
    )
    valid = orig_filtered.loc[orig_filtered.fixations.gt(0), "fixations"]
    assert len(orig_filtered) == len(tp) and int(
        old_trials.fixations.gt(0).sum()
    ) == int(x.loc[mask, "TP_trials_with_fixations"].iloc[0])
    x.loc[
        mask,
        [
            "observers_in_available_records",
            "recorded_TP_trials",
            "TP_trials_with_fixations",
            "mean_available_sequence_count",
            "sd_available_sequence_count",
        ],
    ] = [b.participant.nunique(), len(tp), len(valid), valid.mean(), valid.std()]
    x.to_csv(dest, index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
