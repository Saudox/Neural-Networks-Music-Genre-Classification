# Music genre classification

Assignment 3 Part B · Due 26 December 2026

Put `features_30_sec.csv` from Part A ([GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)) next to `train.py`. Only the CSV is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_model.py
python train.py
```

`check_model.py` checks backpropagation and fits a small training batch.
`train.py` currently prints the split sizes and initial loss.

## Work split

- **Model (done)** — NumPy network, gradient checks and the first sections of [the report](report.md).
- **Training** — Finish early stopping in `train.py`. Save copies of the best weights and biases and restore them at the end. Tune learning rate, hidden width, batch size and patience on validation data. Plot training and validation loss with and without early stopping, using the same initialization and batch order. Mark the stopping epoch and add the plots and settings to the report.
- **Together** — Evaluate the chosen model on the test set and compare with Lab 4 softmax regression. Check whether the test clips match and discuss the results.
