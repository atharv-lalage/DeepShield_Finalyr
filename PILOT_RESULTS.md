# Held-out image comparison

All runs passed source, split, checkpoint, threshold and metric verification.
Each pair uses the same photos. Scores describe this sample only.

Accuracy includes uncertain outcomes in the denominator. Coverage is the share with a decision.
Recall counts uncertain fakes as missed. FPR counts real photos called fake.
A dash means the class is absent. Brier and ECE use unthresholded fake scores. Lower is better.

## Shared production cutoffs

| Split and dataset | Model | N | Correct | Coverage | Fake recall | FPR | Unsure | Brier | ECE | Faces found |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external / FairFace-validation | Original | 28 | 15 (53.6%) | 100.0% | 100.0% | 92.9% | 0 | 0.464 | 0.474 | 0.0% |
| external / FairFace-validation | Training base | 28 | 14 (50.0%) | 100.0% | 0.0% | 0.0% | 0 | 0.359 | 0.311 | 0.0% |
| external / FairFace-validation | Trained | 28 | 14 (50.0%) | 100.0% | 0.0% | 0.0% | 0 | 0.339 | 0.285 | 0.0% |
| external / OpenForensics | Original | 24 | 24 (100.0%) | 100.0% | 100.0% | - | 0 | 0.001 | 0.012 | 100.0% |
| external / OpenForensics | Training base | 24 | 17 (70.8%) | 75.0% | 70.8% | - | 6 | 0.076 | 0.176 | 100.0% |
| external / OpenForensics | Trained | 24 | 17 (70.8%) | 75.0% | 70.8% | - | 6 | 0.070 | 0.170 | 100.0% |
| test / FairFace-train | Original | 12 | 5 (41.7%) | 100.0% | 66.7% | 83.3% | 0 | 0.523 | 0.546 | 0.0% |
| test / FairFace-train | Training base | 12 | 5 (41.7%) | 83.3% | 0.0% | 0.0% | 2 | 0.334 | 0.269 | 0.0% |
| test / FairFace-train | Trained | 12 | 5 (41.7%) | 83.3% | 0.0% | 0.0% | 2 | 0.326 | 0.262 | 0.0% |

## Validation-selected cutoffs

| Split and dataset | Model | N | Correct | Coverage | Fake recall | FPR | Unsure | Brier | ECE | Faces found |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external / FairFace-validation | Original | 28 | 15 (53.6%) | 100.0% | 100.0% | 92.9% | 0 | 0.464 | 0.474 | 0.0% |
| external / FairFace-validation | Training base | 28 | 13 (46.4%) | 92.9% | 0.0% | 0.0% | 2 | 0.359 | 0.311 | 0.0% |
| external / FairFace-validation | Trained | 28 | 12 (42.9%) | 89.3% | 0.0% | 0.0% | 3 | 0.339 | 0.285 | 0.0% |
| external / OpenForensics | Original | 24 | 24 (100.0%) | 100.0% | 100.0% | - | 0 | 0.001 | 0.012 | 100.0% |
| external / OpenForensics | Training base | 24 | 17 (70.8%) | 70.8% | 70.8% | - | 7 | 0.076 | 0.176 | 100.0% |
| external / OpenForensics | Trained | 24 | 17 (70.8%) | 70.8% | 70.8% | - | 7 | 0.070 | 0.170 | 100.0% |
| test / FairFace-train | Original | 12 | 5 (41.7%) | 100.0% | 66.7% | 83.3% | 0 | 0.523 | 0.546 | 0.0% |
| test / FairFace-train | Training base | 12 | 5 (41.7%) | 83.3% | 0.0% | 0.0% | 2 | 0.334 | 0.269 | 0.0% |
| test / FairFace-train | Trained | 12 | 5 (41.7%) | 83.3% | 0.0% | 0.0% | 2 | 0.326 | 0.262 | 0.0% |

## Frozen decision rules

Production calls scores at or below 0.42 real and at or above 0.68 fake.
The validation-selected alternatives use these low and high cutoffs.

- Original uses 0.4 and 0.8.
- Training base uses 0.3 and 0.8.
- Trained uses 0.3 and 0.8.

The original and trained systems share a scene classifier. No candidate was deployed.
Treat single-class datasets as stress checks. Their accuracy cannot measure two-class performance.
A face found somewhere in a scene does not imply the manipulated face was selected.
