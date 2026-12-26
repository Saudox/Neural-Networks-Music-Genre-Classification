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

`train.py` tunes learning rate, batch size, hidden width and patience, then tries a second grid with L2 regularization using validation accuracy and loss. It then reports test accuracy once for the selected configuration and saves the loss comparison to `plots/loss_comparison.png`.

The dataset, virtual environment and Python cache files are excluded from version control.

## PyTorch bonus

Run the same 57–256–10 network with the settings selected by the NumPy search.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python pytorch_bonus.py
```
