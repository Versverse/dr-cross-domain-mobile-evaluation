# Retained ablation configuration provenance

Five saved configurations are retained; Table 3 displays the four configurations following the augmentation-first sequence. All five configurations, including the sampler-only variant, are documented in the provenance table and retained summary CSV.

Original APTOS_retest cell numbers are one-based. In the curated [ablation notebook](../02_notebooks/02_mobilenetv3_ablation.ipynb), Markdown headings preserve the original cell numbers: cell 15 trained the augmentation and augmentation-plus-sampler variants and evaluated the retained full checkpoint; cell 16 trained the baseline and sampler-only variants and evaluated existing augmentation-plus-sampler/full checkpoints. Original cell 5 supplied the main full checkpoint. Checkpoint basenames identify the retained artifacts; see MODEL_ACCESS.md for model archive access.
