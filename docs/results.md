# Results

## Data

476,016 images: 405,339 live and 70,677 non-live.

| Split | Images | Live | Non-live |
|---|---|---|---|
| Train | 336,064 | 286,653 | 49,411 |
| Validation | 62,422 | 54,467 | 7,955 |
| Test | 77,530 | 64,219 | 13,311 |

## Training settings

Both models are ResNet-18 trained from scratch with Adam, class weights of 0.586 (live) and 3.401 (non-live), and a batch size of 128 on four NVIDIA A10 GPUs.

| Setting | Cross-entropy | Focal (gamma 2) |
|---|---|---|
| Starting learning rate | 1e-3 | 3e-4 |
| Early stopping patience | 20 epochs | 12 epochs |
| Mixed precision | off | on |
| Best epoch | 9 | 7 |
| Best validation balanced accuracy | 98.4% | 98.4% |

**This is not a controlled comparison of the two losses,** because other settings also changed. The two models tied on validation. The focal model finds more attacks but rejects more live eyes.

The random seed for the weights was not fixed in these runs, so new runs will give slightly different numbers.

## Data leakage checks

The split keeps subjects apart within each database, but two problems remain:

1. 16,904 images have no subject ID (2,556 of them in the test set), so the same eye could be in both training and test.
2. The IIITD databases may share people. Some of their print attacks were made from images in the IIITD contact lens database.

The same models were scored again without those test images. Nothing was retrained.

| Test set | Live | Non-live | Balanced acc. (cross-entropy) | Balanced acc. (focal) |
|---|---|---|---|---|
| Full | 64,219 | 13,311 | 97.0% | 97.5% |
| Without images that have no subject ID | 63,075 | 11,899 | 96.9% | 97.6% |
| Also without IIITD databases | 62,415 | 10,723 | 97.0% | 97.7% |

## Limitations

- Every type in the test set was also in training, so these results say nothing about new attack types.
- Five types come from one database each: `synthetic`, `postmortem`, `disease`, `contacts+print`, and `replay`. Their low miss rates may partly reflect the source and not the attack.
- `replay` has only 11 test images, all without subject IDs.
- The circle detector was trained by its authors on data that includes some iris databases of diseased and post-mortem eyes. It only sets the crop position, but it is not fully independent of this data.
- Other small overlaps between databases are possible.
