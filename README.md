# iris-pad: Iris Presentation Attack Detection

A ResNet-18 that tells live irises from presentation attacks and other non-live samples, such as printed irises, contact lenses, artificial eyes, and synthetic irises. It was trained and tested on 476,016 near-infrared iris images merged from 19 databases.

## Results

Held-out test set of 77,530 images (64,219 live and 13,311 non-live). Each model was chosen on the validation set and tested once.

| Loss | Accuracy | Balanced accuracy | Live recall | Attack recall |
|---|---|---|---|---|
| Cross-entropy | 98.3% | 97.0% | 99.0% | 95.0% |
| Focal | 98.0% | 97.5% | 98.2% | 96.7% |

The average hides large differences between types. Diseased eyes and artificial eyes are missed most often:

| Type | Test images | Missed (cross-entropy) | Missed (focal) |
|---|---|---|---|
| Diseased eyes | 209 | 32.1% | 10.0% |
| Artificial eyes | 264 | 30.7% | 17.4% |
| Contact lenses | 7,492 | 6.7% | 4.6% |
| Post-mortem | 885 | 0.7% | 0.8% |
| Printouts | 2,503 | 0.5% | 0.4% |
| Synthetic irises | 1,540 | 0.1% | 0.6% |
| Printed contact lenses | 407 | 0.0% | 0.0% |
| Replay (displays) | 11 | 0.0% | 0.0% |

[docs/results.md](docs/results.md) has the training settings, the data leakage checks, and the limitations.

## How it works

1. A small circle detector finds the center of the iris.
2. The image is cropped to 224 x 224 around that center, at its original resolution.
3. A ResNet-18, trained from scratch, classifies the crop as live or attack.

All crops are saved once in a memory-mapped file, so training doesn't read and crop every image again in each epoch. Class weights handle the imbalance between live and non-live images. The data is split by subject within each database.

## Installation

Python 3.9 or newer is required.

```bash
git clone https://github.com/bhuiyanra/iris-pad.git
cd iris-pad
pip install -e .
```

For a GPU, install the PyTorch version that matches your CUDA version first. See [pytorch.org](https://pytorch.org/get-started/locally/).

You also need weights for the circle detector. This code uses the ResNet-18 circle model from [OpenSourceIrisRecognition](https://github.com/CVRL/OpenSourceIrisRecognition). Follow the model download steps for its Python methods, and save the circle model as `weights/circle_model.pth`. The DINOv3-based `circlenet.pth` in that repository is a different model and will not load here.

## Data

The images are not included. Each database has its own license, so please request it from its owners. Describe your images in a CSV file:

```csv
database,image_path,type,subject_id
MyLiveDB,MyLiveDB/001_L_1.png,live,001
MyLiveDB,MyLiveDB/001_L_print.png,print,001
```

See [docs/metadata.md](docs/metadata.md) for the allowed types and the details.

## Usage

**Check your split first.** This looks for ways a person could be in both training and test:

```bash
python scripts/check_split.py --metadata data/metadata.csv
```

**Train:**

```bash
python scripts/train.py \
    --metadata data/metadata.csv \
    --data-root data \
    --circle-weights weights/circle_model.pth \
    --loss focal --lr 3e-4 --amp \
    --output checkpoints/focal.pt
```

It uses all visible GPUs. [scripts/train_sge.sh](scripts/train_sge.sh) is an example job for an SGE cluster.

**Evaluate**, with results for each attack type:

```bash
python scripts/evaluate.py \
    --metadata data/metadata.csv \
    --data-root data \
    --circle-weights weights/circle_model.pth \
    --checkpoints checkpoints/focal.pt \
    --exclude-databases IIITD
```

**Classify your own images:**

```bash
python scripts/predict.py eye1.png eye2.png \
    --checkpoint checkpoints/focal.pt \
    --circle-weights weights/circle_model.pth
```

## Repository structure

```
iris-pad/
├── irispad/                 Python package
│   ├── circle_detector.py   finds and crops the iris
│   ├── metadata.py          reads the metadata CSV
│   ├── splits.py            splits the data by subject
│   ├── dataset.py           PyTorch dataset and crop cache
│   ├── model.py             ResNet-18, focal loss, checkpoints
│   └── metrics.py           accuracy, balanced accuracy, recalls
├── scripts/                 train, evaluate, predict, check_split
├── docs/                    data format and full results
├── examples/                example metadata file
└── tests/                   tests on made-up images
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use made-up images, so they need no data, weights, or GPU.

## Limitations

- **New attack types were not tested.** Every type in the test set was also in training.
- **Some types come from a single database.** For those, the model may have learned the camera or source instead of the attack.
- **This is research code.** It has not been tested as a security product.

## Acknowledgments

The circle detector's architecture comes from the [University of Notre Dame Open Source Iris Recognition Repository](https://github.com/CVRL/OpenSourceIrisRecognition). Please cite it if you use that part.

## Contact

Rasel Ahmed Bhuiyan, University of Notre Dame: [bhuiyanra.github.io](https://bhuiyanra.github.io/)
