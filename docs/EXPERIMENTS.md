# Experimental study

## Protocol

1. Record the dataset version, license, hardware, package versions and random seed.
2. Generate a recording-group split and inspect class frequencies in each partition. Where possible, hold out entire fields or locations using a custom manifest.
3. Train the pixel Random Forest, SegFormer and YOLO-Seg on identical partitions. Fit RF and XGBoost refiners on training components only.
4. Select thresholds and refinement weights on validation data. The implementation uses a fixed default blend weight of 0.35 and confidence threshold of 0.65. Freeze choices before testing.
5. Evaluate once on held-out test recordings. Report per-class IoU, mean IoU, pixel accuracy and confusion matrices. Include class support and absent classes.
6. Compare weed coverage against ground-truth pixel coverage on valid annotated pixels. For comparable coverage, exclude ignored pixels from both numerator and denominator. Report mean absolute error in percentage points.
7. Assess uncertainty with reliability diagrams, expected calibration error and error-versus-coverage curves. Compare image-level alert rates and error rates at validation-selected thresholds.
8. Stratify by lighting metadata, where available, and report sample counts. Apply controlled brightness changes to held-out images as a separate robustness experiment.

## Ablations

Compare each segmenter without refinement against the same segmenter with RF and XGBoost refinement. Compare unmodified inputs with brightness perturbations. Record runtime and peak memory per image. Review rare classes and failure cases manually.

## Reporting

The CLI exports confusion matrices, IoU, brightness-bin accuracy, weed coverage MAE, pixel expected calibration error and image alert/error pairs. Use --brightness-scale 0.65 or 1.35 for controlled lighting experiments. Calibration diagrams and metadata-based stratification require additional analysis. Do not present synthetic demonstration scores as real field results. No field experiment results are claimed in this project.

