# Local GPU experiments

The first pilot and the larger, separate study have different tasks. Compare models within the same study. The default app checkpoint and cutoffs are unchanged. Public samples, trained models and detailed reports stay local under ignored data directories.

- [First pilot results](PILOT_RESULTS.md) compare the original ensemble with a different ViT base and that base after linear-head training. There are 56 FairFace photos with controlled geometric edits and a separate 24-scene OpenForensics sample. All 24 scenes have at least one manipulated face and 18 mix real and manipulated faces. [Le et al., ICCV 2021](https://sites.google.com/view/ltnghia/research/openforensics) list CC BY-NC-SA 4.0. The [Zenodo record](https://zenodo.org/records/5528418) lists CC BY 4.0. Keep this local research sample under the stricter terms pending clarification.
- [Expanded results](PAIRED_RESULTS.md) compare the original directly with a candidate trained from the same ViT checkpoint. Both use the same full-image SigLIP classifier and production fusion policy. The frozen ViT feature extractor and the full-batch linear head used CUDA on an RTX 3050 Laptop GPU with 4 GiB. ONNX face detection ran on CPU. Only the linear head was updated. No multi-face logic was added.

## Expanded dataset and terms

The local source inventory is data/raw/paired-v1/records.json. Each file has a revision, row address, license, provenance and expected SHA-256. Viewer previews were converted to RGB PNG and downscaled to at most 512 pixels on the long side. This changes compression evidence. The samples are a small convenience selection rather than a representative random draw.

- [ComplexDataLab OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake), supplement_edit training rows at d55c35d7425ae688a161c5026000352e0e91d331. The 288 pairs cover nine editors, with 247 FFHQ sources and 41 YFCC15M sources. Original and edited photos inherit their individual terms, including noncommercial and share-alike restrictions. Original author and page are recorded where available. Only documented CC source rows were used. No scraped social media configs were used. Edits include background, text, clothing and expression changes. A fake label records an edit, not necessarily an identity swap.
- [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace), Karkkainen and Joo, CC BY 4.0, revision 54d573cdb8b5af490ba8da9da2799628f6e5c496. Seventy presumed real adult portraits from the 1.25 config, ten per publisher group. Curator labels are not self-identification. This set supports only real-image stress checks, not group fairness or fake recall.
- [Synthetic Identity Faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces), willalexm, CC BY 4.0, revision ee3af7a4c93987f58db492149715ed6236c10729. Seventy generated base portraits of distinct dataset identities. Interpret as a generated-only stress check.

No full dataset redistribution or commercial use is implied. Review source and model terms before any deployment. InsightFace pretrained assets are for [noncommercial research](https://github.com/deepinsight/insightface/tree/master/python-package).

## Reproduction

The local isolated environment .venv-cuda contains the official torch 2.8.0+cu128 wheel and reads existing dependencies through system-site-packages. The original Python installation was left intact. Checkpoints were resolved from data/prepared/hub and data/prepared/insightface. The prepared split uses seed 42 with 334 training, 72 validation, 72 test and 236 external images. The 48 LongCat pairs are entirely external. Two linked files were quarantined. No matching pixels or difference hashes within distance three were found across the pilot and expanded study. Identity separation is limited by available metadata. Unknown overlaps with pretraining cannot be excluded.

Use these commands from the repository root in a fresh working copy with the same dependencies and cached models. The first command requests public samples over the network. Skip acquisition and preparation where the manifest already exists. The viewer may change or reject pages. Verify the saved manifest fingerprint before comparing results. The current study used 0bad123e827cd6d531afc410fbb1b0706c366b5ebd2e8d482623e375fb5f1437.

~~~powershell
.venv-cuda/Scripts/python.exe -B -m scripts.paired_sources
.venv-cuda/Scripts/python.exe -B -m scripts.paired_manifest
.venv-cuda/Scripts/python.exe -B -m scripts.run_paired
.venv-cuda/Scripts/python.exe -B -m unittest discover -s tests -v
~~~

The Python runner checks CUDA, skips complete stages and preserves existing outputs. The first 20-epoch experiment remains under data/prepared/paired-head. A 300-epoch run under data/prepared/paired-head-extended reached the lowest validation loss. Its validation thresholds were frozen before holdout scoring. The heldout_report module verifies saved predictions against both the source manifest and recomputed metrics. Run it with the manifest, result directory and a new Markdown filename to regenerate the tables.

---

# Image experiments

Run from the repository root. Use Python 3.10+ with Pillow. Full evaluation also needs the project's inference dependencies. The offline evaluation scripts do not send images to explanation services. Store images, annotations and reports under ignored data/raw or data/prepared directories. Reports include original metadata and should stay private.

## Reproduce the ingestion smoke check

~~~powershell
python -B -m scripts.public_smoke data/raw/smoke
python -B -m unittest discover -s tests -v
~~~

The first command verifies SHA-256 values from [the source inventory](scripts/smoke_sources.json) and recomputes partitions. On a fresh checkout, append --restore with a new directory to copy the three installed scikit-image 0.25.2 PNGs and read only a 4 MiB prefix of the pinned DiffusionDB archive. This opt-in mode requires network access. The paired dataset acquisition command above is separate.

| Used source | Version and rights | Limitations |
|---|---|---|
| [scikit-image data](https://scikit-image.org/docs/0.25.x/api/skimage.data.html) | 0.25.2. NASA astronaut public domain, camera by Lav Varshney and Chelsea by Stefan van der Walt CC0 | Three presumed photographs including a cat. No independently verified forensic originals. |
| [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) | fb620fbe49fa4420e0734bd9c0df11f51176b61f, CC0-1.0. First three PNGs in images/part-000001.zip | Stable Diffusion output, arbitrary subject matter. No assurance of unique prompts, face presence or demographics. |

This six-file set is deliberately tiny and **source perfectly predicts class**. It is only for workflow checks. Do not train, tune, benchmark or draw demographic conclusions from it.

## Collect a real benchmark

[FairFace](https://github.com/dchen236/FairFace) lists CC BY 4.0 and provides annotated face images. These can support a real-image audit after reviewing actual annotations and usage rights. [OpenForensics](https://sites.google.com/view/ltnghia/research/openforensics) lists CC BY-NC-SA 4.0 for its multi-face forgery data. Review the relevant release and attribution requirements before acquisition. Neither is included. The CNN paper's DFFD is another candidate pending access and rights review. Preserve source-defined evaluation sets. Do not reassign official test images to training.

Obtain matched real and manipulated examples from multiple independent sources, including consented Indian/South Asian examples with reviewed annotations. Include diverse lighting, compression, authentic edits and unseen generator families. Keep face replacements, synthetic portraits and general synthetic scenes separate by kind. Avoid source-specific processing or watermarks that predict the label. The older download_datasets helper is optional raw acquisition only. Its directories and numeric folder labels are insufficient provenance.

Create a JSON array in data/raw/study/records.json. Put images below that directory. One example record follows.

~~~json
[
  {
    "path": "collection/001.png",
    "dataset": "collection",
    "version": "release-or-commit",
    "source": "collection:asset-001",
    "license": "documented-license",
    "label": "fake",
    "label_source": "curator labels release X row 001",
    "kind": "face replacement",
    "identity_ids": ["study:person-1", "study:person-2"],
    "source_ids": ["study:original-7", "study:donor-9"]
  }
]
~~~

Use explicit real or fake labels verified against the publisher's schema. Record the immutable asset URI or unique origin ID as source. Add expected_sha256 when available. Give all derived copies, crops and donor/target images shared source_ids. Canonicalize pseudonymous identity_ids across datasets. Missing IDs limit leakage protection. Optionally add group, annotation_source and verified_annotation set to true **only after human review of reliable supplied annotations**. Omit them if unknown. The flag records the curator's assertion. Software cannot certify truth or consent. Reports separate groups by dataset, annotation source and exact label. Review small counts before interpretation.

~~~powershell
python -B -m scripts.image_data data/raw/study/records.json data/raw/study/manifest.json --seed 42 --external independent_collection
~~~

Replace independent_collection with an exact dataset name. Repeat --external for more datasets. Omit it for internal evaluation only. Entire held-out datasets are excluded from fitting. Linked internal examples are quarantined. All non-held-out input must be eligible for development splitting. For an official test partition, give it a distinct dataset key and hold it out.

The builder links matching bytes, oriented RGB pixels, source keys, identities and near duplicates within three bits of a 64-bit difference hash. Links are transitive. Inspect components for missed crops and false matches, especially low-texture images. Resolve remaining matches with source_ids before freezing. Linked files still count as separate images in metrics. Remove duplicate copies before benchmarking. A seeded greedy assignment targets 70/15/15 class proportions and requires both labels in every internal partition. Actual counts depend on components. Freeze the entire manifest before training. Do not add records or search seeds after inspecting test results. Verification rehashes all files for integrity. Only the selected partition reaches the predictor.

## Offline prerequisites and execution

Restore authorized local checkpoints with their configuration and image processor files. The two inference repositories and training base listed Apache-2.0 in public Hub metadata when checked. Confirm the intended use independently. No checkpoint files ship here.

| Role | Repository and pinned revision | Fake class |
|---|---|---|
| Fallback ViT | dima806/deepfake_vs_real_image_detection @ 29e4cf9efc543845610045f6ba7e88e5cf9d9301 | 1 |
| SigLIP | prithivMLmods/deepfake-detector-model-v1 @ c5cb24c6a159dd2b57ca15c6a1065bd0ce8fa380 | 0 |
| Optional training base | prithivMLmods/Deepfake-Detection-Exp-02-21 @ adf169cf452ea42f80d8cdca1302c8c9d09d1725 | 0 |

Place these snapshots in the usual Hugging Face Hub cache at the listed revisions. Supply authorized buffalo_sc ONNX files under ~/.insightface/models/buffalo_sc. Only the detection module is requested. A local models/weights/finetuned-vit directory takes precedence over the fallback. Check its training provenance for overlap before using it. An invalid local checkpoint or unclear labels cause an error. Unknown pretraining overlap cannot be ruled out.

~~~powershell
python -B -m scripts.eval data/raw/study/manifest.json data/raw/study/validation.json
python -B -m scripts.eval data/raw/study/manifest.json data/raw/study/test.json --frozen data/raw/study/validation.json
~~~

For optional fine-tuning run the following **before opening the test partition** and pass --candidate data/prepared/candidate to both evaluation commands with separate output names. The trainer uses train only for fitting and validation loss for checkpoint choice. Supply appropriately prepared still images for ViT training. Training uses the supplied images and augmentations, while inference uses a detected face crop when possible. Check this distribution difference.

~~~powershell
python -B -m scripts.finetune data/raw/study/manifest.json data/prepared/candidate
~~~

Choose candidates on validation only. Predeclare final comparisons and evaluate once. Reports are write-once. Validation freezes a threshold pair minimizing mean per-class cost (wrong decision 1, review 0.25, correct 0). Test checks the manifest, model and validation membership. Thresholds never change production. The evaluation stops on inference errors rather than silently dropping cases.

## Read the results

- baseline uses corrected label order and production cutoffs of 0.42 and 0.68. candidate applies validation thresholds to the same scores. legacy_index_zero reconstructs the old index assumption on those outputs, isolating that bug only. ViT and SigLIP use the baseline thresholds for comparison.
- Each split has per-image scores, overall and per-dataset results, manipulation kinds and eligible groups. Inspect external datasets separately. No independent generalization result exists without an external set.
- Accuracy across all images counts abstentions as unsuccessful. Decided accuracy excludes them. Coverage, uncertain counts by class, TP, TN, FP, FN, fake precision, recall and F1 accompany these measures. Recall counts abstained positives as missed. FNR counts only explicit real decisions among actual fakes. FPR uses all real images. Undefined rates are null.
- Brier score and ten equal-width-bin expected calibration error use the fake score on all images, including abstentions. Bin triples contain count, summed fake score and positive count. Threshold changes alone cannot improve calibration. The API's legacy confidence is maximum binary support. Use verdict.fake_score and label for images. Uncertain has is_fake null.
- No frequency branch, multi-face decision policy or demographic performance improvement has been validated. Future frequency experiments should compare original crops against enhanced crops on the same frozen partitions.
