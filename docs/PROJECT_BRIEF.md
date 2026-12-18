# Intelligent Precision Agriculture

## Problem

Manual scouting makes it difficult to quantify weed pressure consistently across large fields. Images offer a way to locate plants and estimate their projected coverage while retaining a visual record for review.

## Aim

Develop and evaluate a hybrid computer vision system that identifies crop and weed groups, segments plant pixels, estimates weed coverage and flags uncertain predictions.

## Objectives

1. Prepare raw CropAndWeed images and semantic masks with recording-level splits.
2. Train a pixel Random Forest baseline and compare it with SegFormer and YOLO-Seg.
3. Train RF and XGBoost classifiers on component shape and color features.
4. Measure class IoU, weed coverage error and confidence calibration.
5. Examine lighting sensitivity and deliver a dashboard for field inspection.

## System design

Images are paired with raw label masks and mapped to Fine24 groups plus soil. The segmentation model produces class evidence per pixel. An optional classifier uses connected-component shape and color features to refine class probabilities. The reporting layer calculates projected coverage and flags low-confidence areas. The dashboard displays overlays and exports inspection reports.

## Scope and limitations

Fine24 includes grouped labels, so some outputs represent multiple species. A single image cannot establish whether a plant is a weed in every farming context. Coverage is measured in image pixels and requires camera calibration to estimate physical area. Results depend on field conditions, class balance and annotation quality. Synthetic examples only demonstrate software operation.

## Expected deliverables

The repository provides implementation, training commands, evaluation tools, dashboard and tests. A field-trained model, measured results and conclusions require access to the dataset and execution of the training experiments described in EXPERIMENTS.md.
