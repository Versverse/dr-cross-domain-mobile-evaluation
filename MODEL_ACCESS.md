# Model archive

The companion `Model_Archive_S1.zip` is kept outside the GitHub source tree. It contains `PeerJCS_models_20261019/`, with all four PyTorch checkpoints and all four float32 TFLite models. The model files are unchanged. `MODEL_IDENTITIES.json` records all eight expected identities.

Extract the archive next to this repository, then run from the repository root:

```console
python connect_model_archive.py --models ../PeerJCS_models_20261019
```

This verifies all eight SHA-256 values before creating `10_offline_fidelity/reproduction/local_config.json`. It refuses to overwrite an existing configuration. Set the authorized original and processed image roots in that configuration, then follow the inference README.

Two TFLite files are also retained in the original Android project's asset paths so the app source keeps its expected structure.

Before releasing this candidate, the authors must provide an accessible archival location for the companion archive and cite its persistent identifier in the final repository and journal declaration. There is no live archive link in this local package yet.
