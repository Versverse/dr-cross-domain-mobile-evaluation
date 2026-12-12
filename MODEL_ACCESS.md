# Model archive

The companion `Model_Archive_S1.zip` (containing `PeerJCS_models_20261019/` with all four PyTorch `.pth` checkpoints and all four float32 `.tflite` models) is distributed separately from this GitHub source tree due to binary size limits. Expected filenames, byte sizes, and SHA-256 digests for all eight model files are recorded in [`MODEL_IDENTITIES.json`](MODEL_IDENTITIES.json).

## Obtaining and connecting the model archive

- **Access**: The companion Zenodo archive for the study code, supporting data, and model files (`Model_Archive_S1.zip` / `PeerJCS_models_20261019/`) is available at [https://doi.org/10.5281/zenodo.24085561](https://doi.org/10.5281/zenodo.24085561).

After downloading and extracting `Model_Archive_S1.zip` next to this repository, run from the repository root:

```console
python connect_model_archive.py --models ../PeerJCS_models_20261019
```

This verifies all eight SHA-256 checksums before creating `10_offline_fidelity/reproduction/local_config.json` (refusing to overwrite an existing configuration). Set the authorized original and processed image root paths in that configuration, then follow [`10_offline_fidelity/reproduction/README.md`](10_offline_fidelity/reproduction/README.md).

Two float32 TFLite models (`aptos_fixedsplit_efficientnet_lite0_float32.tflite` and `aptos_fixedsplit_mobilenetv3_large_float32.tflite`) are also included directly under `03_android/AptosEdgeTest/app/src/main/assets/` so the Android Studio project builds as packaged.
