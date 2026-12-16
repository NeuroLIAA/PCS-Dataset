# Paired-Condition Scene Dataset (PCS)

Code for *Eye movements during target-present and target-absent search in paired natural scenes*.

PCS uses the same scene in target-present (TP) and target-absent (TA) search.
Different observers search for different cues. Pairing by scene lets us ask
whether images that take longer to search in TP also take longer in TA.

This repository contains code, a licensed worked example and a scene grouping
key. It does not distribute participant records, the full scene collection or
the original experimental target cues. The dataset has a reserved
[Zenodo DOI: 10.5281/zenodo.25307173](https://doi.org/10.5281/zenodo.25307173).
The record is a draft. The DOI will resolve after publication; file access
is currently planned to be restricted.

## Start with the open example

Use Python 3.13 (tested locally on Windows) and Git. From this checkout:

```sh
python -m venv .venv
# Activate .venv in your shell, then:
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python reproduce.py --out outputs
```

This generates Figure 2, the spatial feature maps and the 22 image descriptors
for scene 0039. No API credentials or participant files are needed. The original
photo credits and permitted uses are in [examples](examples/README.md).

## Reproduce the five figures with authorised access

Extract the eye-tracking archive locally **outside the Git checkout**. Pass the
directory containing `derivatives/`, not the ZIP or the Pyxations subdirectory.
Keep the accompanying `pcs_analysis/` folder beside `eye_tracking/`.

```sh
python reproduce.py --eye-tracking /path/to/eye_tracking --out /path/to/private-results
```

Use a private output directory: the analysis produces observer partition
assignments and trial-level counts as well as aggregate results.
The script reads the retained index and the selected-eye event tables;
it does not re-detect eye movements. The sample files are unnecessary here.

The full run writes the manuscript's event-coverage table to
`event_coverage.csv` in the output directory. Join it to
`pcs_analysis_trials.tsv` on `participant_id`, `session` and
`bids_trial_number`, reading the identifiers as strings. Each row includes
the scene and counts of saved search-phase `fixations` and `saccades` before
plot filtering. A zero means that no event of that type was saved for the
trial. Of 9,176 retained trials, 19 lack fixations and 18 lack saccades;
17 are in both groups. Keep this file with the participant data.

| Output | Calculation | Code |
|---|---|---|
| Figure 1 | Fixation densities on the same workshop scene; one unit of mass per observer | [Task and gaze plots](figures/plots.py) |
| Figure 2 | TP annotation, Laplacian, HOG and Gabor responses | [Feature maps](image_characteristics/plot_maps.py) |
| Figure 3 | Fixation durations, saccade amplitudes, directions and peak velocities | [Pyxations plots](figures/plots.py) |
| Figure 4 | Paired signed-rank comparisons and scene/participant Spearman correlations | [Behavioural plots](figures/plots.py) |
| Figure 5 | 500 observer splits; source-group bootstrap conditional on the reference split | [Reliability](analysis/summary.py) |
| Table 1 | Cross-resource comparison, with COCO-Search18 test and final PCS cohort | [Resource scripts](analysis/resource_comparison/README.md) |
| Table 2 | Exclusion counts from 12,185 acquired responses to 9,176 retained trials | [Quality control](preprocessing/README.md) |
| Table 3 | Inventory of the four deposit components | [Record structure](preprocessing/README.md) |

Expected checks: 83 participants, 189 scenes, 4,951 TP and 4,225 TA trials;
164,084 positive finite fixation durations and 165,040 saccades. Figure 4
correlations are 0.271 by scene and 0.319 by participant. The median split-half
correlations are 0.830 (TP) and 0.505 (TA). Font metrics and rendering can
vary between Matplotlib versions.

The full figure run was checked against the local release candidate. The
scripts for the original acquisition, exclusions and external comparisons
document earlier processing stages that cannot be reconstructed from the
retained cohort alone.

## Additional workflows

- [Experiment and stimulus selection](acquisition/README.md) — PsychoPy,
  counterbalancing, candidate screening and object annotation.
- [Eye tracking and QC](preprocessing/README.md) — source processing,
  recorded vs selected eyes, BIDS conversion and data requirements.
- [Image characteristics](image_characteristics/README.md) — maps and
  YOLOv5x6 detections on the final 189 scenes.
- [Software citation](CITATION.cff) — cite the exact Git revision and the
  dataset separately.

The original PCS code is distributed under the [MIT licence](LICENSE).
The photos, external datasets, detector weights and software dependencies
retain their respective terms.
