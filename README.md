# Diabetic retinopathy cross-domain and on-device evaluation

Supporting code and numerical records for **Cross-domain evaluation and on-device validation of deep learning models for diabetic retinopathy grading**, by Lu Qing and Khairunnisa Hasikin.

## Datasets and preprocessing

Obtain the photographs from [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) and [MESSIDOR-2](https://www.adcis.net/en/third-party/messidor2/), and the external labels from [Google Brain MESSIDOR-2 DR grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades). Follow the providers' access, citation and reuse terms.

Use the exact image membership in [04_manifests](04_manifests/). The retained development split contains 2,929 training and 733 tuning/validation images. External evaluation includes 1,744 gradable MESSIDOR-2 images. Annotation correspondence and exclusions are in [09_label_provenance](09_label_provenance/).

Follow [01_preprocessing/README.md](01_preprocessing/README.md) for the recovered APTOS preprocessing script, dependencies and path settings. The accompanying repacking utility checks an existing processed ZIP against the manifests. The training notebook reads the retained preprocessed archives.

## Training and external evaluation

Open [01_training_and_external_evaluation.ipynb](02_notebooks/01_training_and_external_evaluation.ipynb) in Google Colab. Cell numbers below count all cells, including Markdown, in this packaged notebook.

1. Mount Drive in cell 3. Set `zip_path` and `extract_path` in cell 5 for the processed APTOS ZIP.
2. Set `SPLIT_ROOT` and a new `OUT_DIR` in cell 7. Use `RUN_TRAINING=True` for training or `False` to evaluate existing checkpoints under `OUT_DIR/checkpoints`. Outputs are saved in `checkpoints`, `predictions` and `tables`.
3. Set `M2_ZIP_PATH` and `EXTRACT_BASE` in cell 9. Set the model checkpoint paths, external input root and output directory in cell 11, then run inference on MESSIDOR-2 using the frozen APTOS checkpoints.
4. For Table 3, use [02_mobilenetv3_ablation.ipynb](02_notebooks/02_mobilenetv3_ablation.ipynb) with the [configuration guide](15_ablation_provenance/README.md).

The training notebook requires PyTorch, torchvision, timm, NumPy, pandas, Pillow, tqdm, scikit-learn and openpyxl. It uses Adam, focal loss, weighted sampling and augmentation, with checkpoint selection by tuning/validation quadratic weighted kappa. Historical Colab package versions are unverified. The later inference and statistical environments are documented separately.

## Models and conversion

The companion `Model_Archive_S1.zip` contains four PyTorch checkpoints and four float32 TFLite models. See [MODEL_ACCESS.md](MODEL_ACCESS.md) for access status and model identities. After extracting it next to this repository, run from the repository root:

```console
python connect_model_archive.py --models ../PeerJCS_models_20261019
```

Set the authorized image paths in the resulting `10_offline_fidelity/reproduction/local_config.json`. Follow the [desktop inference guide](10_offline_fidelity/reproduction/README.md) for dependency versions, model comparisons, encoding checks and output locations.

The recovered [conversion script](05_verification/sources/convert_fixedsplit_checkpoints_to_tflite.py) exports through ONNX to float32 TFLite. In a working copy, configure `BASE_DIR`, validation image paths and a new `OUTPUT_DIR`. It requires PyTorch, timm, NumPy, Pillow, ONNX, ONNX Runtime, TensorFlow and onnx2tf, and writes models, logs and verification CSVs. Historical conversion package versions are unverified.

## Android workflows

- Follow [03_android/README.md](03_android/README.md) to build the original Gradle app and prepare the 100-image timing inputs.
- Follow [11_android_validation_source/README.md](11_android_validation_source/README.md) to prepare and run the later 218-image validation. It provides the SDK, Java and library requirements, build commands, device instructions and output retrieval steps.
- Retained timing evidence is in [05_verification](05_verification/). Later device comparisons and environment records are in [12_android_fidelity](12_android_fidelity/).

On Windows, use `git clone --config core.autocrlf=false <repository-url>` to preserve the original bytes for the Android SHA-256 checks.

## Statistical analysis

From the repository root, use separate Python 3.12 environments for the two workflows:

```console
python -m pip install -r requirements_statistics.txt
python run_statistics.py
```

This recalculates threshold and calibration results from retained predictions and writes `07_statistics/recomputed`.

```console
python -m pip install -r requirements_source_intervals.txt
python run_source_intervals.py
```

This recalculates source confidence intervals and writes a `recomputed` folder in the source interval directory. Use fresh output directories for reruns. To check the complete archive, extract `Code_and_Data_S1.zip` and run `python verify_package.py` from the extracted directory.

## Citation and reuse

Cite the manuscript and the original dataset sources. Add the published deposit's version DOI when citing this code snapshot. See [LICENSE_STATUS.md](LICENSE_STATUS.md) for software and model reuse status. Dataset-provider and third-party software terms apply.
