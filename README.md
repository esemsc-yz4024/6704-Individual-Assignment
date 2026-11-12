# COMP6704 Individual Assignment

Yuchen Zhang

This project compares gradient descent, Nesterov accelerated gradient, and Adam on the same L2-regularized logistic regression objective. The model classifies freestyle and breaststroke from smartwatch IMU data.

## Dataset

The data come from the smartwatch swimming study by Brunner et al. Download the pinned snapshot and copy its `data/processed_30hz_relabeled/` directory into this repository's `data/` directory. The expected layout is `data/processed_30hz_relabeled/<swimmer>/<session>.csv`. [Brunner et al., ISWC 2019](https://doi.org/10.1145/3341163.3347719) · [Dataset snapshot](https://github.com/brunnergino/swimming-recognition-lap-counting/tree/468ee355675b51fb3b9ad9d992ef7b807ae1af4f)

## Run

From the repository root:

```sh
conda env create --file environment.yml
conda activate comp6704-individual-assignment
python run.py
python -m pytest -q
```

`run.py` prints the feature matrix shapes, the SciPy reference objective value, and the loss, gradient norm, and stopping status for each optimizer on the training set. The current Adam run uses a learning rate of `0.01`.
