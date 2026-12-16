# Scene features and object detections

The open example uses features.arrays and plot_maps.draw. The feature vector
contains log Laplacian variance, nine mean HOG bins and twelve log mean
Gabor magnitudes. The spatial maps use a 256 × 192 grey grid. See the article
for the target-size comparison, which uses the manual boxes.

To rerun the object annotations with authorised access to all original files:

```sh
python image_characteristics/detect_pcs_objects.py YOLOV5_ROOT SCENES_DIR MAP_ARCHIVE.zip OUT_DIR
```

This optional workflow requires the original YOLOv5 source/weights, PyTorch
2.7.0, torchvision 0.22.0, OpenCV 4.12 and the detector's own dependencies.
Use a trusted source tree and checkpoint. The script checks the checkpoint
and stimulus hashes. The archive provides image_characteristics/map_manifest.csv
and target_present_roi.csv. A new set of JPEGs cannot substitute for these
stimuli. No weights are distributed here.

The detector uses the final images, a nominal input size of 832, augmented
inference, confidence 0.25 and class-aware NMS at IoU 0.45. The original
minimum count for screening video frames does not apply. Each detection
contains source coordinates and the corresponding 1024 × 768 display
coordinates. Detector outputs are predictions, not manually verified objects.
The manual TP target regions are a separate table.
