# Music genre classification

We wrote a neural network in NumPy and checked it against PyTorch. Both versions started from the same weights, saw the same mini-batches and made the same predictions on all 150 test clips. That includes the 39 they got wrong.

[Explore the 47 configurations](https://saudox.github.io/Neural-Networks-Music-Genre-Classification/) by learning rate, layer width and regularization.

| Model | Test accuracy |
| --- | ---: |
| Softmax regression baseline | 76% |
| NumPy, one hidden layer | 74% |
| PyTorch, same configuration | 74% |

The best validation run reached 84%. After tuning the width, learning rate and L2 penalty, we got just one more test clip right than the original network. The [experiment notes](experiments.md) include the full search and how we chose the checkpoint.

![Training and validation loss with and without early stopping](plots/loss_comparison.png)

## Check the gradients

In a Python virtual environment, run the numerical checks with and without L2.

```sh
python -m pip install -r requirements.txt
python check_model.py
```

## Train on the clips

Put the GTZAN feature file `features_30_sec.csv` in the project root. We use the 1,000-row version with one row per 30-second clip. The loader excludes `filename`, `length` and `label` from the inputs and standardizes the remaining 57 features using training statistics.

```sh
python check_model.py
python train.py
```

With the CSV present, the checks also fit a small batch of 30 clips. Training uses a stratified 70/15/15 split and writes the plot above.

For the comparison, install PyTorch and run `python pytorch_comparison.py`. It uses the selected settings directly, so you can skip the NumPy search if you just want to run that model.
