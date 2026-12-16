# Eye tracking and behavioural selection

The acquisition archive contains 128 sessions from 86 participants. The
data deposit is designed to include 124 sessions from the 83 retained
participants. Only 122 sessions contributed to the 9,176-trial analysis.
The four parts are eye tracking, experiment, image characteristics and a
worked example. The deposit does not include the native EDFs.

## Starting from the deposit

Use the top-level reproduce.py. It reads:

- pcs_analysis/pcs_analysis_trials.tsv (beside eye_tracking/): participant and session
  labels, BIDS trial number, scene, target condition, key, correctness and RT.
- eye_tracking/derivatives/Pyxations/sub-*/ses-*/beh/*eyelink_physioevents.tsv.gz and the
  corresponding JSON sidecars: saved fixation and saccade events, already
  assigned to a working eye. Only search-phase events are used.

The join key is participant, session and trial number. The eye(s) recorded by
the device can change between blocks. The selected eye used for event analysis
is a separate field. The analysis preserves the historical event detection.
Trial RTs use tracker messages; the duration exclusion used sample timestamps.

## Source audit (requires original, non-distributed files)

```sh
python preprocessing/quality.py rt_dataframe.csv trial_quality.csv
```

Alternatively pass the original Pyxations derivative root instead of the
second CSV to reconstruct quality measures from native metadata. The program
prints sequential counts and verifies all eight exclusion stages of Table 2.
It requires the pre-exclusion records, including responses that did not pass
quality control. The last check counts distinct keys over all answered trials,
before any filtering, then applies the exclusion to the historical cohort.
The retained index alone cannot recover the excluded trials.

The archive directory documents the data producers' workflow. Do not run
these on the release itself: some acquisition notebooks write task tables.
The notebook uses its constructed df in the last event-writing cell.
The scripts expect the original acquisition tree, calibration metadata,
preliminary archive and/or the local EDF2ASC utility (SR Research).

1. dataset_io.py and the RT notebook: message timing and response coding.
2. audit_historical_eye.py: compare saved eye choice against Pyxations
   v0.2.10 and v0.3.0, using a checkout containing those tags.
3. prepare_zenodo_eye_candidate.py: initial cohort audit and pseudonymisation.
   Its intermediate ZIP is **not** the release.
4. reexport_pcs_raw_bids.py: regenerate raw traces from hash-verified EDFs
   while preserving existing derivative files and the retained index.
   For raw export use Pyxations commit 11e513fcb605eb36884ce56137582fa15478e554
   plus pyxations_initial_gap.patch (apply with git apply in that checkout).
   This accounts for recordings beginning with many missing coordinates.
   The patch is unnecessary for reading the released derivatives.
5. finalise_pcs_bids.py: apply pyxations_event_metadata.patch to that same
   Pyxations checkout and run the script with the re-export ZIP and a new
   output ZIP as arguments. This updates sidecars and moves the analysis
   index outside the BIDS root. No patch is needed to read the deposit.

All source-level QC outputs must remain private. Internal checks on file
integrity and timing do not establish conformance with the official BIDS validator.
