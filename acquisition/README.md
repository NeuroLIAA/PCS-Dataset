# Acquisition sources

The three PsychoPy Builder projects correspond to the first half, second half
and practice task. Use PsychoPy 2022.2.5 and the corresponding counterbalanced
lists in the experiment archive. Running the original task requires the
original stimuli and EyeLink apparatus, which are not included here.

The notebooks and helper scripts document how candidates and complementary
lists were generated. Outputs and credentials have been removed. The recorded
lists, not a new randomisation, define the actual experiment. The historical
web screen used Detectron2 Mask R-CNN R101-FPN; the video screen used a custom
YOLOv5x6 driver. The latter requires the acquisition version of detect.py,
including frame-selection arguments. These historical APIs and search
results are not expected to be reproducible today. In particular, the
historical video query's licence parameter does not establish permission to
redistribute any video. The scripts are provided for provenance, not as a
route to recover third-party media. No search is made by reproduce.py.

For the later uniform object annotations see [image characteristics](../image_characteristics/README.md).
