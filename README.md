# Intelligent Precision Agriculture

A complete research prototype for multi-class crop and weed segmentation, coverage estimation, uncertainty screening and field inspection reports.

## Quick start

Use Python 3.11. From this folder, run the following in PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open the local address printed by Streamlit. The included demonstration model and sample images are synthetic. They verify the application workflow and have no established field accuracy. On macOS or Linux, use .venv/bin/python in the commands.

On Windows, start_dashboard.bat also creates the environment and launches the dashboard. The examples/ folder contains a synthetic inspection report, overlay, class mask and evaluation output.

## What is included

- Streamlit dashboard for image and video inspection, class overlays, uncertainty maps and downloadable reports.
- Random Forest pixel segmentation baseline with RGB, HSV, vegetation and texture features.
- Random Forest and XGBoost component classifiers for optional feature-based refinement.
- SegFormer semantic segmentation training and inference.
- YOLO segmentation training, inference and conversion from semantic masks to approximate instance polygons.
- Recording-group train/validation/test splits, evaluation, brightness-stratified metrics and tests.
- Command-line image and video inspection, class ID masks and HTML/JSON reports.

## Data

The [CropAndWeed repository](https://github.com/cropandweed/cropandweed-dataset) provides the original dataset documentation and license. Review its license before downloading or using the data. The source dataset is intended for non-commercial research use. The full dataset is not bundled.

The project uses the official Fine24 grouping, plus soil. It contains eight crop groups and sixteen weed groups. Some groups combine species. Raw IDs absent from the Fine24 mapping and the generic vegetation ID 255 are ignored in semantic training and evaluation. The original dataset has additional categories that can be supported by editing agri/labels.py and retraining all models.

Download official archives with the helper if desired. This can require substantial bandwidth and disk space.

~~~powershell
python scripts/download_dataset.py --out data/cropandweed
~~~

Arrange extracted files so the root contains images/ and labelIds/CropAndWeed/. The mask files must be single-channel raw-ID PNGs with the same stems and dimensions as the images. Other mapped labelIds variants must not be used as raw masks. The helper extracts the archives as provided and prints the expected layout. See the upstream repository if the archive layout differs.

The default split groups stems beginning with ave-#### or vwg-#### by recording. For other naming schemes, supply a CSV with columns stem,group and pass --manifest groups.csv to data commands. At least three independent groups are required. The same seed and manifest must be used throughout training and evaluation. Check class balance and geographic overlap before publishing results.

## Train and evaluate

The examples use python to mean the Python executable in your environment. Activate the virtual environment or substitute its full executable path.

~~~powershell
python cli.py split --data data/cropandweed --out reports/split.json
python cli.py train-pixel --data data/cropandweed --out models/pixel
python cli.py train-refiner --data data/cropandweed --out models/rf.joblib --algorithm rf
python cli.py train-refiner --data data/cropandweed --out models/xgb.joblib --algorithm xgb
python cli.py evaluate --data data/cropandweed --model models/pixel --out reports/pixel.json
python cli.py evaluate --data data/cropandweed --model models/pixel --refiner models/xgb.joblib --out reports/pixel-xgb.json
~~~

Create the reports directory first, or choose an existing output directory. Training can consume significant memory on the full dataset. Reduce --per-class for the pixel baseline if needed. The refiner learns from ground-truth components; its performance on predicted components must be evaluated separately.

### Deep models

Install the optional dependencies. Select a PyTorch build appropriate for your GPU using the [PyTorch installation guide](https://pytorch.org/get-started/locally/) if CUDA is needed. Initial model weights require internet access.

~~~powershell
python -m pip install -r requirements-deep.txt
python cli.py train-segformer --data data/cropandweed --out models/segformer --epochs 10 --batch 2
python cli.py export-yolo --data data/cropandweed --out data/yolo
python cli.py train-yolo --dataset data/yolo/dataset.yaml --out models/yolo --epochs 50 --batch 4
python cli.py evaluate --data data/cropandweed --model models/segformer --out reports/segformer.json
python cli.py evaluate --data data/cropandweed --model models/yolo --out reports/yolo.json
~~~

SegFormer uses a pretrained B0 checkpoint and selects the best validation loss. YOLO uses connected components and external contours as approximate instances. Touching plants may merge and holes are discarded. Unmapped pixels are omitted from polygons and effectively treated as background by YOLO. YOLO does not predict a soil instance. Its pixel probabilities are an approximation derived from instance scores, and missed detections appear as confident background.

### Inspect images and videos

~~~powershell
python cli.py image --input field.jpg --model models/segformer --out reports/field
python cli.py video --input field.mp4 --model models/segformer --out reports/video --stride 5
~~~

Image output includes overlay.png, class_ids.png, report.json and report.html. Video output includes an annotated H.264 MP4 and per-frame JSON. Stride selects every Nth frame and reduces output frame rate accordingly. Choose the model directory and optional refiner in the dashboard sidebar.

### Reproduce the synthetic smoke test

~~~powershell
python cli.py demo-data --out data/demo
python cli.py train-pixel --data data/demo --out models/demo
python cli.py evaluate --data data/demo --model models/demo --out demo-metrics.json
python -m pytest -q
~~~

Synthetic shapes are deliberately simple. Their scores do not measure field performance.

## Measurement and interpretation

Coverage is the proportion of all processed image pixels assigned to each class. Weed coverage sums the weed classes. It is projected image coverage and does not estimate ground area without camera calibration. Low-confidence pixels remain included in coverage. The dashboard alerts when at least 5% of pixels fall below the selected maximum-probability threshold. Background can dominate this statistic. Confidence is uncalibrated and cannot reliably detect every unfamiliar plant.

Evaluation reports pixel accuracy, class IoU, mean IoU over classes with nonzero union, a confusion matrix and accuracy by image brightness. Evaluation ignores unmapped ground-truth pixels. Inference limits the longest side to 768 pixels, so metrics and masks are computed at that resolution. SegFormer also resizes to its training size internally. Small weeds can be lost during resizing.

## Research questions

1. Does component-level refinement improve mean IoU and weed coverage error over the pixel baseline and deep models?
2. How does performance change across lighting conditions and recording sessions?
3. How well do low-confidence alerts identify high-error images?

Use the same recording-level split for every model. Report per-class IoU, coverage absolute error, confidence calibration and runtime alongside overall metrics. Compare lighting groups using original metadata where available. The built-in brightness bins are a proxy and can be affected by soil and scene composition. Test synthetic brightness changes on held-out images and keep the unmodified test set for primary results. See docs/EXPERIMENTS.md for the proposed study design.

## Project layout

- agri/ contains data loading, features, model adapters, metrics and reporting.
- app.py is the dashboard.
- cli.py is the command-line interface.
- assets/ contains synthetic sample images.
- models/demo/ contains the synthetic demonstration model.
- scripts/ contains the dataset downloader.
- tests/ contains automated checks.

## References

- Steininger et al., [The CropAndWeed Dataset](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf), WACV 2023.
- [SegFormer](https://arxiv.org/abs/2105.15203).
- [Ultralytics documentation](https://docs.ultralytics.com/).
- [XGBoost documentation](https://xgboost.readthedocs.io/).

The prototype is intended for research and human-reviewed inspection. Validate on local fields before using predictions for agronomic decisions.

Load only trusted model directories and refiner files. Joblib model files can execute code during loading. Review the Ultralytics license before distributing or deploying YOLO models.

