# Frequency experiment

Images by partition: {'train': 636, 'test': 136, 'external': 319, 'validation': 138}.
GPU: NVIDIA GeForce RTX 3050 Laptop GPU. The ViT-B/16 backbone remained frozen. Three linear probes were trained.
Selected multi-scale weight 0.5, Fourier weight 0.5. Low and high cutoffs [0.4, 0.7].
Fusion and cutoff selection used only matched OpenFake validation pairs. Coverage rules maximize validation accuracy with at least 90% validation coverage. All rows except Selected and coverage rules use the same 0.42 and 0.68 cutoffs.
Accuracy includes abstentions as unsuccessful. Coverage measures definitive answers. A dash means the class was absent.
The external authentic and generated portrait sets are separate single-class checks. Do not combine them into an accuracy estimate.
Ranking counts edits given a higher fake score than their own source. JPEG rows reuse the same pairs after quality-85 compression.

## Interpretation

Under validation-fitted high-coverage cutoffs, fusion got 81/122 internal matched images correct versus 68/122 for the original. The unseen FLUX.2-dev comparison was 73/144 versus 72/144. JPEG recompression reversed that one-image advantage.

The high-coverage rule is effectively binary. On 50 external Indian-labeled real portraits, it yielded 43 original versus 8 fusion false positives. The subgroup table below uses different rules (original production versus the first validation-selected review policy). There is no matched Indian-labeled fake set.

The original production cutoffs left 80/122 images undecided for fusion. Keep the experiment separate. Changes in preprocessing, classifier and thresholds prevent attributing the gain solely to frequency features.

[Method, sources and limitations](FREQUENCY_WORKFLOW.md)

## holdout / FairFace (140)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 14 (10.0%) | 96.4% | - | 86.4% | 5 | 0.831 | 0.880 | - |
| Single-scale probe | 129 (92.1%) | 92.1% | - | 0.0% | 11 | 0.081 | 0.264 | - |
| Multi-scale probe | 115 (82.1%) | 82.1% | - | 0.0% | 25 | 0.113 | 0.315 | - |
| Spectrum probe | 99 (70.7%) | 75.7% | - | 5.0% | 34 | 0.143 | 0.334 | - |
| Fusion | 113 (80.7%) | 80.7% | - | 0.0% | 27 | 0.118 | 0.325 | - |
| Selected | 111 (79.3%) | 79.3% | - | 0.0% | 29 | 0.118 | 0.325 | - |
| Original, coverage rule 0.339999 / 0.340001 | 13 (9.3%) | 100.0% | - | 90.7% | 0 | 0.831 | 0.880 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 122 (87.1%) | 100.0% | - | 12.9% | 0 | 0.118 | 0.325 | - |

Publisher annotations only. These real photos cannot measure missed fakes by group.

| Group | N | Original false alarms | Selected false alarms | Selected uncertain |
|---|---:|---:|---:|---:|
| Black | 15 | 14 | 0 | 6 |
| East Asian | 15 | 13 | 0 | 2 |
| Indian | 50 | 42 | 0 | 13 |
| Latino_Hispanic | 15 | 12 | 0 | 2 |
| Middle Eastern | 15 | 13 | 0 | 0 |
| Southeast Asian | 15 | 12 | 0 | 4 |
| White | 15 | 15 | 0 | 2 |

## holdout / FairFace-development (7)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 1 (14.3%) | 100.0% | - | 85.7% | 0 | 0.785 | 0.848 | - |
| Single-scale probe | 6 (85.7%) | 85.7% | - | 0.0% | 1 | 0.100 | 0.291 | - |
| Multi-scale probe | 3 (42.9%) | 42.9% | - | 0.0% | 4 | 0.182 | 0.406 | - |
| Spectrum probe | 6 (85.7%) | 85.7% | - | 0.0% | 1 | 0.088 | 0.271 | - |
| Fusion | 6 (85.7%) | 85.7% | - | 0.0% | 1 | 0.120 | 0.338 | - |
| Selected | 6 (85.7%) | 85.7% | - | 0.0% | 1 | 0.120 | 0.338 | - |
| Original, coverage rule 0.339999 / 0.340001 | 1 (14.3%) | 100.0% | - | 85.7% | 0 | 0.785 | 0.848 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 6 (85.7%) | 100.0% | - | 14.3% | 0 | 0.120 | 0.338 | - |

## holdout / OpenFake (122)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 66 (54.1%) | 98.4% | 57.4% | 49.2% | 2 | 0.386 | 0.364 | 38/61 |
| Single-scale probe | 50 (41.0%) | 62.3% | 23.0% | 6.6% | 46 | 0.231 | 0.065 | 43/61 |
| Multi-scale probe | 38 (31.1%) | 49.2% | 18.0% | 4.9% | 62 | 0.234 | 0.091 | 40/61 |
| Spectrum probe | 38 (31.1%) | 44.3% | 19.7% | 6.6% | 68 | 0.230 | 0.056 | 48/61 |
| Fusion | 34 (27.9%) | 34.4% | 14.8% | 0.0% | 80 | 0.223 | 0.071 | 48/61 |
| Selected | 22 (18.0%) | 23.8% | 3.3% | 0.0% | 93 | 0.223 | 0.071 | 48/61 |
| Original, coverage rule 0.339999 / 0.340001 | 68 (55.7%) | 100.0% | 63.9% | 52.5% | 0 | 0.386 | 0.364 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 81 (66.4%) | 100.0% | 73.8% | 41.0% | 0 | 0.223 | 0.071 | - |

## holdout / OpenFake-FLUX-dev (144)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 69 (47.9%) | 95.8% | 65.3% | 66.7% | 6 | 0.446 | 0.427 | 36/72 |
| Single-scale probe | 41 (28.5%) | 43.8% | 18.1% | 5.6% | 81 | 0.242 | 0.090 | 59/72 |
| Multi-scale probe | 36 (25.0%) | 48.6% | 13.9% | 12.5% | 74 | 0.273 | 0.132 | 36/72 |
| Spectrum probe | 33 (22.9%) | 45.1% | 9.7% | 6.9% | 79 | 0.268 | 0.092 | 38/72 |
| Fusion | 20 (13.9%) | 29.2% | 4.2% | 1.4% | 102 | 0.260 | 0.119 | 39/72 |
| Selected | 16 (11.1%) | 22.9% | 4.2% | 1.4% | 111 | 0.260 | 0.119 | 39/72 |
| Original, coverage rule 0.339999 / 0.340001 | 72 (50.0%) | 100.0% | 72.2% | 72.2% | 0 | 0.446 | 0.427 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 73 (50.7%) | 100.0% | 58.3% | 56.9% | 0 | 0.260 | 0.119 | - |

## holdout / SyntheticIdentity (35)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 28 (80.0%) | 91.4% | 80.0% | - | 3 | 0.090 | 0.163 | - |
| Single-scale probe | 33 (94.3%) | 94.3% | 94.3% | - | 2 | 0.044 | 0.184 | - |
| Multi-scale probe | 31 (88.6%) | 88.6% | 88.6% | - | 4 | 0.062 | 0.239 | - |
| Spectrum probe | 3 (8.6%) | 11.4% | 8.6% | - | 31 | 0.192 | 0.430 | - |
| Fusion | 15 (42.9%) | 42.9% | 42.9% | - | 20 | 0.115 | 0.335 | - |
| Selected | 12 (34.3%) | 34.3% | 34.3% | - | 23 | 0.115 | 0.335 | - |
| Original, coverage rule 0.339999 / 0.340001 | 32 (91.4%) | 100.0% | 91.4% | - | 0 | 0.090 | 0.163 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 35 (100.0%) | 100.0% | 100.0% | - | 0 | 0.115 | 0.335 | - |

## holdout / SyntheticIdentity-development (7)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 6 (85.7%) | 100.0% | 85.7% | - | 0 | 0.086 | 0.174 | - |
| Single-scale probe | 7 (100.0%) | 100.0% | 100.0% | - | 0 | 0.038 | 0.179 | - |
| Multi-scale probe | 5 (71.4%) | 71.4% | 71.4% | - | 2 | 0.093 | 0.279 | - |
| Spectrum probe | 1 (14.3%) | 14.3% | 14.3% | - | 6 | 0.205 | 0.444 | - |
| Fusion | 2 (28.6%) | 28.6% | 28.6% | - | 5 | 0.136 | 0.362 | - |
| Selected | 2 (28.6%) | 28.6% | 28.6% | - | 5 | 0.136 | 0.362 | - |
| Original, coverage rule 0.339999 / 0.340001 | 6 (85.7%) | 100.0% | 85.7% | - | 0 | 0.086 | 0.174 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 7 (100.0%) | 100.0% | 100.0% | - | 0 | 0.136 | 0.362 | - |

## jpeg / OpenFake (122)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 67 (54.9%) | 99.2% | 59.0% | 49.2% | 1 | 0.374 | 0.354 | 37/61 |
| Single-scale probe | 50 (41.0%) | 63.9% | 23.0% | 4.9% | 44 | 0.231 | 0.089 | 46/61 |
| Multi-scale probe | 39 (32.0%) | 49.2% | 16.4% | 3.3% | 62 | 0.234 | 0.083 | 39/61 |
| Spectrum probe | 35 (28.7%) | 41.0% | 18.0% | 8.2% | 72 | 0.231 | 0.032 | 48/61 |
| Fusion | 30 (24.6%) | 30.3% | 11.5% | 0.0% | 85 | 0.223 | 0.057 | 47/61 |
| Selected | 22 (18.0%) | 23.0% | 6.6% | 0.0% | 94 | 0.223 | 0.057 | 47/61 |
| Original, coverage rule 0.339999 / 0.340001 | 67 (54.9%) | 100.0% | 65.6% | 55.7% | 0 | 0.374 | 0.354 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 83 (68.0%) | 100.0% | 77.0% | 41.0% | 0 | 0.223 | 0.057 | - |

## jpeg / OpenFake-FLUX-dev (144)

| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ensemble | 68 (47.2%) | 95.8% | 61.1% | 62.5% | 6 | 0.438 | 0.417 | 39/72 |
| Single-scale probe | 41 (28.5%) | 44.4% | 16.7% | 5.6% | 80 | 0.242 | 0.089 | 58/72 |
| Multi-scale probe | 38 (26.4%) | 51.4% | 16.7% | 12.5% | 70 | 0.272 | 0.146 | 38/72 |
| Spectrum probe | 31 (21.5%) | 41.0% | 9.7% | 6.9% | 85 | 0.268 | 0.097 | 36/72 |
| Fusion | 23 (16.0%) | 30.6% | 4.2% | 2.8% | 100 | 0.260 | 0.085 | 36/72 |
| Selected | 19 (13.2%) | 25.0% | 4.2% | 1.4% | 108 | 0.260 | 0.085 | 36/72 |
| Original, coverage rule 0.339999 / 0.340001 | 72 (50.0%) | 100.0% | 68.1% | 68.1% | 0 | 0.438 | 0.417 | - |
| Fusion, coverage rule 0.459999 / 0.460001 | 71 (49.3%) | 100.0% | 59.7% | 61.1% | 0 | 0.260 | 0.085 | - |
