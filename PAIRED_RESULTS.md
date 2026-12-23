# Held-out image comparison

All runs passed source, split, checkpoint, threshold and metric verification.
Each pair uses the same photos. Scores describe this sample only.

Accuracy includes uncertain outcomes in the denominator. Coverage is the share with a decision.
Recall counts uncertain fakes as missed. FPR counts real photos called fake.
A dash means the class is absent. Brier and ECE use unthresholded fake scores. Lower is better.

## Shared production cutoffs

| Split and dataset | Model | N | Correct | Coverage | Fake recall | FPR | Unsure | Brier | ECE | Faces found |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external / FairFace | Original | 70 | 5 (7.1%) | 97.1% | - | 90.0% | 2 | 0.855 | 0.901 | 100.0% |
| external / FairFace | Trained | 70 | 36 (51.4%) | 77.1% | - | 25.7% | 16 | 0.328 | 0.520 | 100.0% |
| external / OpenFake-LongCat | Original | 96 | 48 (50.0%) | 100.0% | 64.6% | 64.6% | 0 | 0.434 | 0.434 | 44.8% |
| external / OpenFake-LongCat | Trained | 96 | 47 (49.0%) | 99.0% | 8.3% | 8.3% | 1 | 0.313 | 0.275 | 44.8% |
| external / SyntheticIdentity | Original | 70 | 54 (77.1%) | 94.3% | 77.1% | - | 4 | 0.134 | 0.203 | 95.7% |
| external / SyntheticIdentity | Trained | 70 | 8 (11.4%) | 90.0% | 11.4% | - | 7 | 0.424 | 0.618 | 95.7% |
| test / OpenFake | Original | 72 | 37 (51.4%) | 91.7% | 52.8% | 47.2% | 6 | 0.364 | 0.355 | 36.1% |
| test / OpenFake | Trained | 72 | 33 (45.8%) | 87.5% | 8.3% | 11.1% | 9 | 0.289 | 0.238 | 36.1% |

## Validation-selected cutoffs

| Split and dataset | Model | N | Correct | Coverage | Fake recall | FPR | Unsure | Brier | ECE | Faces found |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| external / FairFace | Original | 70 | 3 (4.3%) | 94.3% | - | 90.0% | 4 | 0.855 | 0.901 | 100.0% |
| external / FairFace | Trained | 70 | 8 (11.4%) | 37.1% | - | 25.7% | 44 | 0.328 | 0.520 | 100.0% |
| external / OpenFake-LongCat | Original | 96 | 48 (50.0%) | 97.9% | 64.6% | 64.6% | 2 | 0.434 | 0.434 | 44.8% |
| external / OpenFake-LongCat | Trained | 96 | 41 (42.7%) | 77.1% | 8.3% | 8.3% | 22 | 0.313 | 0.275 | 44.8% |
| external / SyntheticIdentity | Original | 70 | 54 (77.1%) | 88.6% | 77.1% | - | 8 | 0.134 | 0.203 | 95.7% |
| external / SyntheticIdentity | Trained | 70 | 8 (11.4%) | 60.0% | 11.4% | - | 28 | 0.424 | 0.618 | 95.7% |
| test / OpenFake | Original | 72 | 36 (50.0%) | 87.5% | 58.3% | 47.2% | 9 | 0.364 | 0.355 | 36.1% |
| test / OpenFake | Trained | 72 | 26 (36.1%) | 63.9% | 11.1% | 11.1% | 26 | 0.289 | 0.238 | 36.1% |

## Matched source checks

Each edit should receive a higher fake score than its own original. Equal scores do not count as wins. Same verdict uses the shared production cutoffs, including uncertainty.

| Dataset | Model | Edit scored higher | Same verdict |
|---|---|---:|---:|
| OpenFake | Original | 21/36 | 25/36 |
| OpenFake | Trained | 21/36 | 29/36 |
| OpenFake-LongCat | Original | 30/48 | 38/48 |
| OpenFake-LongCat | Trained | 35/48 | 46/48 |

## Frozen decision rules

Production calls scores at or below 0.42 real and at or above 0.68 fake.
The validation-selected alternatives use these low and high cutoffs.

- Original uses 0.3 and 0.51.
- Trained uses 0.3 and 0.6.

The original and trained systems share a scene classifier. No candidate was deployed.
Treat single-class datasets as stress checks. Their accuracy cannot measure two-class performance.
A face found somewhere in a scene does not imply the manipulated face was selected.
