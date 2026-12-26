# Music genre classification

Place `features_30_sec.csv` from Part A next to `train.py`. Create an environment and install the requirements:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then run:

```bash
python check_model.py
python train.py
```

`train.py` compares learning rates, batch sizes, hidden layer widths and patience using validation accuracy. It then reports test accuracy for the selected configuration and saves the loss comparison to `plots/loss_comparison.png`.

The dataset, virtual environment and Python cache files are excluded from version control.
