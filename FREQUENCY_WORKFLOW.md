# Image frequency experiment

[Held-out report](FREQUENCY_RESULTS.md) ? [Previous pilot](PILOT_RESULTS.md) ? [Previous paired comparison](PAIRED_RESULTS.md)

This is a local research candidate. The production ensemble is unchanged.

## Design

Chen, Li and Hu, *Multi-Scale High-Frequency Vision Transformer for Face Forgery Detection*, IEEE TBIOM 7(4), 2025, pages 743?745, Figure 4 and equations 1?5, supplied in the project. The implementation pools the position-embedded 14 by 14 patch grid with 2 by 2 and 7 by 7 max pooling. It prepends the same class token to each pooled sequence, shares the encoder across the three sequences, and sums the normalized class vectors. The unpooled vector is also trained separately as a control.

This adaptation uses the existing pinned ViT-B/16 instead of ViT-S, full unenhanced images, a frozen backbone and linear probes. It does not replicate the paper's random partition, patch loss or single-center metric learning. A separate experimental probe uses per-channel windowed Fourier log magnitudes and residual statistics at three scales. Its addition is independent of the paper. No identity, filename, publisher group or editor labels enter the classifier.

Three probes are trained with full-batch AdamW on the GPU. Normalization is fitted on train only. The validation loss selects epochs, and matched validation pairs select the fusion weight by Brier score. The first cutoff policy treats a review as costing a quarter of an error. A second policy, frozen before holdout, optimizes correct decisions subject to at least 90% validation coverage. The latter can effectively remove abstentions. All systems are also shown at the original cutoffs. The extra JPEG pass uses the same pairs recompressed at quality 85, not a second independent sample.

## Data and limitations

[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) supplement_edit provided FFHQ and YFCC15M photos with AI edits. The per-row CC licenses vary and include noncommercial and share-alike terms. The dataset is for local research. [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace) and [Synthetic Identity Faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces) are CC BY 4.0. Revisions, source URLs, publisher attribution, processing and hashes are in data/raw/frequency-v1/records.json. Only public previews were used. They are capped at 512 pixels, converted to RGB and saved as PNG. Preview compression and publisher-specific processing could be learned instead of manipulation traces.

The acquisition sampled 480 original/edit pairs, 190 FairFace photos and 90 synthetic base identities. Eight origins were excluded in screening, leaving 1,229 images. The split groups source-linked records and checks exact and near-duplicate pixels against prior datasets. It cannot guarantee identity isolation where identifiers are missing. The fresh pages did not include LongCat, so the preset fallback held out the entire FLUX.2-dev editor. Other FLUX variants occur in training. This is an editor holdout, not an unseen generator family. The 70 publisher-labeled Indian portraits include 13 training, four validation, three internal test and 50 external images. These are presumed real only. They do not establish group-specific fake recall. Development portraits also have source/class confounding. Give most weight to the matched original/edit pairs.

## Run locally

Use the existing CUDA environment and model caches. The predictor takes one local image and prints scores plus experimental decisions. It does not call an explanation service.

~~~powershell
.venv-cuda/Scripts/python.exe -B -m scripts.frequency_experiment predict --image data/raw/smoke/astronaut.png
.venv-cuda/Scripts/python.exe -B -m unittest discover -s tests
~~~

For a fresh workspace with the same checkpoint files and dependencies, run the commands below once. The first command accesses public datasets. The split also needs the previous pilot, paired and smoke manifests for overlap checks. The viewer can skip pages, so preserve the local manifest and results. Do not tune on these held-out results.

~~~powershell
.venv-cuda/Scripts/python.exe -B -m scripts.paired_sources --expanded
.venv-cuda/Scripts/python.exe -B -m scripts.frequency_data
.venv-cuda/Scripts/python.exe -B -m scripts.frequency_experiment train
.venv-cuda/Scripts/python.exe -B -m scripts.frequency_experiment holdout
.venv-cuda/Scripts/python.exe -B -m scripts.frequency_experiment jpeg
.venv-cuda/Scripts/python.exe -B -m scripts.frequency_report
~~~

Validation, weights and per-image results remain local under data/prepared/frequency-v1. The report checks manifest and checkpoint fingerprints and recomputes all displayed metrics.
