# Cross-domain evaluation and on-device validation of deep learning models for diabetic retinopathy grading

## Description

This repository provides the supporting code, dataset manifests, retained prediction and calibration outputs, statistical verification scripts, and Android on-device validation projects for the manuscript **"Cross-domain evaluation and on-device validation of deep learning models for diabetic retinopathy grading"** by Lu Qing and Khairunnisa Hasikin (*PeerJ Computer Science*).

The repository evaluates four deep learning architectures (**EfficientNet-Lite0**, **MobileNetV3-Large**, **MobileViT-S**, and **ResNet-50**) trained on a fixed APTOS 2019 development split and externally evaluated on MESSIDOR-2 without threshold tuning on the external cohort, together with source-selected operating-point transfer, referable diabetic retinopathy (DR) calibration diagnostics, PyTorch-to-TFLite conversion fidelity, and Android device runtime validation.

## Dataset Information

Original retinal fundus photographs are **not** redistributed in this repository due to dataset provider terms. Obtain the images and external labels directly from their official sources:

- **APTOS 2019 Blindness Detection (source development cohort)**: [Kaggle Competition Data](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)
  - Fixed development split used in this study: **2,929** training images and **733** tuning/validation images across five DR grades (`0_No_DR`, `1_Mild`, `2_Moderate`, `3_Severe`, `4_Proliferate_DR`).
- **MESSIDOR-2 (external evaluation cohort)**: [ADCIS MESSIDOR-2](https://www.adcis.net/en/third-party/messidor2/)
- **Google Brain MESSIDOR-2 DR Grades (external reference labels)**: [Kaggle Dataset](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades)
  - External evaluation cohort: **1,744** gradable images from **874** paired-eye examinations (see exclusions and annotation correspondence in [`09_label_provenance/`](09_label_provenance/)).

Exact image membership and split manifests are recorded in [`04_manifests/`](04_manifests/):
- [`04_manifests/fixed_train_split_manifest.csv`](04_manifests/fixed_train_split_manifest.csv)
- [`04_manifests/fixed_val_split_manifest.csv`](04_manifests/fixed_val_split_manifest.csv)
- [`04_manifests/messidor2_manifest.csv`](04_manifests/messidor2_manifest.csv)

## Code Information

### Root Entry Scripts
- [`run_statistics.py`](run_statistics.py): Recomputes operating-point, calibration, and Figure 2 bootstrap statistics from retained predictions into `07_statistics/recomputed/` (no GPU or original images required).
- [`run_source_intervals.py`](run_source_intervals.py): Recomputes Table 2 and Table 5 source-domain bootstrap confidence intervals into `13_source_intervals/recomputed/` (no GPU or original images required).
- [`verify_saved_fidelity.py`](verify_saved_fidelity.py): Performs a portable arithmetic and decision-consistency recheck of saved desktop PyTorch/ONNX/TFLite paired outputs into `10_offline_fidelity/recomputed/`.
- [`verify_saved_android.py`](verify_saved_android.py): Performs a portable identity and arithmetic verification of saved Android device run records into `12_android_fidelity/recomputed/`.
- [`connect_model_archive.py`](connect_model_archive.py): Verifies SHA-256 checksums of the companion model archive (`PeerJCS_models_20261019/`) and generates `10_offline_fidelity/reproduction/local_config.json`.

### Directory Structure
- [`01_preprocessing/`](01_preprocessing/): Original APTOS crop/resize/CLAHE preprocessing script (`aptos_preprocessing_original.py`), manifest verification/repacking tool (`repack_from_manifests.py`), sample comparison script, and `requirements.txt`.
- [`02_notebooks/`](02_notebooks/): Google Colab notebooks for four-model training & MESSIDOR-2 external evaluation (`01_training_and_external_evaluation.ipynb`) and Table 3 MobileNetV3 ablation (`02_mobilenetv3_ablation.ipynb`).
- [`03_android/`](03_android/): Original Gradle Android Studio project (`AptosEdgeTest`) and `android_100_image_manifest.csv` for 100-image on-device latency timing.
- [`04_manifests/`](04_manifests/): Frozen train/validation/external image split manifests.
- [`05_verification/`](05_verification/): Retained prediction CSVs, Figure 3 latency scripts/outputs, TFLite export script (`sources/convert_fixedsplit_checkpoints_to_tflite.py`), and bootstrap verification scripts.
- [`07_statistics/`](07_statistics/): Calibration and operating-point statistical analysis scripts (`analysis/extend_statistics.py`, `analysis/verify_and_prepare_manuscript.py`) and executed results.
- [`08_figures/`](08_figures/): Publication figures (`Figure1_study_design_*`, `Figure2_errors_and_calibration_*`).
- [`09_label_provenance/`](09_label_provenance/): MESSIDOR-2 annotation correspondence, excluded ungradable image list, and provenance audit.
- [`10_offline_fidelity/`](10_offline_fidelity/): Desktop PyTorch vs. TFLite conversion fidelity logs, paired CSVs, and portable reproduction suite (`reproduction/`).
- [`11_android_validation_source/`](11_android_validation_source/): Native Java/Android SDK validation app (`FidelityActivity.java`, `build_manual.py`, `prepare_device_inputs.py`) for the 218-image paired experiment.
- [`12_android_fidelity/`](12_android_fidelity/): Completed Android device logs (Huawei DBR-W00, Android 12) and comparison audits.
- [`13_source_intervals/`](13_source_intervals/): Source-domain 2,000-draw bootstrap interval script (`recompute_source_intervals.py`), frozen thresholds, and audited outputs.
- [`15_ablation_provenance/`](15_ablation_provenance/): Configuration provenance table for the MobileNetV3 Table 3 ablation runs.

## Requirements

Use separate Python environments for statistical verification and inference reproduction as specified below:

1. **Statistical analysis (`run_statistics.py`)** — Python 3.12 ([`requirements_statistics.txt`](requirements_statistics.txt)):
   - `numpy==2.3.5`, `pandas==3.0.1`, `pillow`
2. **Source-domain confidence intervals (`run_source_intervals.py`)** — Python 3.10+ / 3.12 ([`requirements_source_intervals.txt`](requirements_source_intervals.txt)):
   - `numpy==1.26.4`
3. **Image preprocessing (`01_preprocessing/`)** — ([`01_preprocessing/requirements.txt`](01_preprocessing/requirements.txt)):
   - `numpy>=1.26,<2`, `opencv-python==4.10.0.84`, `tqdm>=4.66,<5`
4. **Desktop inference & encoding fidelity (`10_offline_fidelity/reproduction/`)** — Python 3.12 ([`requirements_inference.txt`](10_offline_fidelity/reproduction/requirements_inference.txt)):
   - `torch==2.8.0` (CPU), `torchvision==0.23.0` (CPU), `timm==1.0.15`, `numpy==1.26.4`, `Pillow==11.3.0`, `ai-edge-litert==2.1.2`, `opencv-python-headless==4.10.0.84`
5. **Verification plotting (`05_verification/`)** — ([`05_verification/requirements.txt`](05_verification/requirements.txt)):
   - `numpy`, `pandas`, `reportlab` (optional: `pdf2image` and Poppler for PNG rendering)
6. **Training & ablation notebooks (`02_notebooks/`)** — Google Colab / Python 3 with GPU:
   - PyTorch, `torchvision`, `timm`, `numpy`, `pandas`, `Pillow`, `tqdm`, `scikit-learn`, `openpyxl`
7. **Android applications (`03_android/` and `11_android_validation_source/`)**:
   - `03_android/AptosEdgeTest`: Android Studio + Gradle (configured with TensorFlow Lite `2.16.1` and OpenCV `4.10.0`).
   - `11_android_validation_source`: JDK (`javac`/`keytool`) and Android SDK Build Tools `36.0.0` with platform `android-36.1`.

## Usage Instructions

### 0. Clone the Repository
On Windows, disable CRLF auto-conversion so Android and script SHA-256 verification matches original bytes:
```console
git clone --config core.autocrlf=false https://github.com/Versverse/dr-cross-domain-mobile-evaluation.git
cd dr-cross-domain-mobile-evaluation
```

### 1. Reproduce Statistical Analyses and Saved Audits (No Images or GPU Required)
All retained-prediction statistics and saved-output integrity checks run directly from the repository root:

```console
# A. Thresholds, calibration diagnostics, and Figure 2 bootstrap (writes 07_statistics/recomputed/)
python -m pip install -r requirements_statistics.txt
python run_statistics.py

# B. Source-domain Table 2 and Table 5 confidence intervals (writes 13_source_intervals/recomputed/)
python -m pip install -r requirements_source_intervals.txt
python run_source_intervals.py

# C. Saved desktop conversion and Android fidelity rechecks (standard library only)
python verify_saved_fidelity.py
python verify_saved_android.py
```
*(When rerunning, move or rename `07_statistics/recomputed/` or pass `--output NEW_DIR` to `run_source_intervals.py` so existing results are preserved.)*

### 2. Full End-to-End Reproduction (Requires External Datasets & Model Weights)
1. **Preprocess APTOS 2019 images**: Configure `SOURCE_CLASSIFIED_DIR` and `TARGET_PREPROCESSED_DIR` in a working copy of [`01_preprocessing/aptos_preprocessing_original.py`](01_preprocessing/aptos_preprocessing_original.py), install `01_preprocessing/requirements.txt`, and run the script. See [`01_preprocessing/README.md`](01_preprocessing/README.md) for manifest verification (`repack_from_manifests.py`).
2. **Train and evaluate in Google Colab**: Open [`02_notebooks/01_training_and_external_evaluation.ipynb`](02_notebooks/01_training_and_external_evaluation.ipynb) in Colab, mount Google Drive, configure the preprocessed ZIP/split paths, and run cells in order (set `RUN_TRAINING=True` to retrain or `False` to evaluate existing checkpoints). For Table 3 ablations, run [`02_notebooks/02_mobilenetv3_ablation.ipynb`](02_notebooks/02_mobilenetv3_ablation.ipynb) alongside [`15_ablation_provenance/README.md`](15_ablation_provenance/README.md).
3. **Connect model weights & run desktop fidelity checks**: Download the companion Zenodo archive ([https://doi.org/10.5281/zenodo.24085561](https://doi.org/10.5281/zenodo.24085561), `PeerJCS_models_20261019/`, see [`MODEL_ACCESS.md`](MODEL_ACCESS.md)), place it beside the repository, and run:
   ```console
   python connect_model_archive.py --models ../PeerJCS_models_20261019
   ```
   Edit the authorized image root paths in `10_offline_fidelity/reproduction/local_config.json`, then follow [`10_offline_fidelity/reproduction/README.md`](10_offline_fidelity/reproduction/README.md).
4. **Export float32 TFLite models**: Configure paths in [`05_verification/sources/convert_fixedsplit_checkpoints_to_tflite.py`](05_verification/sources/convert_fixedsplit_checkpoints_to_tflite.py) to export PyTorch checkpoints through ONNX to float32 TFLite.
5. **Build and run Android validation**:
   - Original 100-image timing app: follow [`03_android/README.md`](03_android/README.md).
   - 218-image paired fidelity validation app: follow [`11_android_validation_source/README.md`](11_android_validation_source/README.md) and [`12_android_fidelity/README.md`](12_android_fidelity/README.md).

## Methodology

1. **Preprocessing (`01_preprocessing/`)**: Fundus images are converted to grayscale, thresholded at intensity `15` to locate the largest external contour, cropped to a centered square bounding box, resized to `224 x 224` using `cv2.INTER_AREA`, and contrast-enhanced using CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) on the LAB `L` channel.
2. **Model Development & Ablation (`02_notebooks/`)**: EfficientNet-Lite0, MobileNetV3-Large, MobileViT-S, and ResNet-50 are trained on the fixed 2,929-image APTOS split using Adam, focal loss, weighted class sampling, and image augmentation, selecting checkpoints by tuning/validation quadratic weighted kappa (QWK) on the 733-image split. MobileNetV3-Large ablations isolate augmentation and weighted sampling contributions.
3. **External Evaluation, Thresholding & Calibration (`07_statistics/`, `13_source_intervals/`)**: Referable DR is defined as grades 2–4 (sum of predicted probabilities for grades 2–4). Referral thresholds matching 90%, 95%, 98%, and 99% sensitivity are selected solely on APTOS and applied unchanged to MESSIDOR-2. Uncertainty is quantified via 2,000-draw percentile bootstraps (`PCG64`, image-level for APTOS and examination-cluster-level for 874 paired-eye MESSIDOR-2 examinations), alongside Brier score, 10-bin equal-count ECE, and logistic calibration intercept/slope diagnostics.
4. **Conversion & On-Device Validation (`05_verification/`, `10_offline_fidelity/`, `11_android_validation_source/`, `12_android_fidelity/`)**: Checkpoints are exported to float32 TFLite and compared against desktop PyTorch (`timm`) and LiteRT (`ai-edge-litert`), followed by paired on-device execution on a Huawei DBR-W00 (Android 12 / API 31, TFLite 2.16.1, OpenCV 4.10.0, 4 threads, XNNPACK).

## Citations

If you use this repository, please cite our manuscript and the underlying dataset publications:

- **This study**: Qing L, Hasikin K. Cross-domain evaluation and on-device validation of deep learning models for diabetic retinopathy grading. *PeerJ Computer Science* (under review).
- **Code, data, and model archive (Zenodo)**: Qing L, Hasikin K. Cross-domain evaluation and on-device validation of deep learning models for diabetic retinopathy grading — supporting code, data, and models. Zenodo. https://doi.org/10.5281/zenodo.24085561
- **APTOS 2019**: Karthik, Maggie, Dane S. APTOS 2019 Blindness Detection. Kaggle; 2019. Available at: https://www.kaggle.com/competitions/aptos2019-blindness-detection
- **MESSIDOR-2**: Decencière E, Zhang X, Cazuguel G, Laÿ B, Cochener B, Trone C, Gain P, Ordonez R, Massin P, Erginay A, Charton B, Klein JC. Feedback on a publicly distributed image database: the Messidor database. *Image Analysis & Stereology*. 2014;33(3):231–234. doi:10.5566/ias.1155
- **Google Brain MESSIDOR-2 DR Grades**: Krause J, Gulshan V, Rahimy E, Karth P, Widner K, Corrado GS, Peng L, Webster DR. Grader variability and the importance of reference standards for evaluating machine learning models for diabetic retinopathy. *Ophthalmology*. 2018;125(8):1264–1272. doi:10.1016/j.ophtha.2018.01.034

## License & Contribution Guidelines

- **License**: Code and documentation authored in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Third-party datasets (APTOS 2019, MESSIDOR-2, Google Brain labels) and software libraries/pre-trained backbones remain subject to their respective providers' licenses and terms of use.
- **Contributions & Support**: For bug reports, reproducibility questions, or pull requests, please open an issue or pull request on the [GitHub repository](https://github.com/Versverse/dr-cross-domain-mobile-evaluation/issues), or contact the corresponding author at `khairunnisa@um.edu.my`.
