# Music genre classification

## Data

We used the 1,000 clips in `features_30_sec.csv`. Removing the filename and length left 57 features per clip. We encoded the ten genres as integers from 0 to 9.

We shuffled each genre separately with seed 42 and assigned 70 clips to training, 15 to validation and 15 to testing. We standardized each feature using its training mean and standard deviation.

## Network

The selected network has 128 hidden units with ReLU and 10 output units with softmax. For a batch of feature vectors $X$, the forward pass is

$$
H = \max(0, XW_1 + b_1), \qquad P = \mathrm{softmax}(HW_2 + b_2).
$$

Each row of $P$ gives the genre probabilities for one clip. We subtract the largest logit in each row before exponentiating to avoid overflow. The predicted genre is the one with the highest probability.

## Backpropagation

For a batch of $m$ clips, we minimize the mean cross-entropy

$$
L = -\frac{1}{m} \sum_{i=1}^{m} \log P_{i,y_i}.
$$

With one-hot labels $Y$, the gradient at the output is $D_2 = (P-Y)/m$. In the code we subtract 1 at each correct class index instead of building a separate label matrix. We propagate this gradient through the output weights and zero out entries where ReLU was inactive.

$$
D_1 = (D_2 W_2^T) \odot \mathbf{1}_{H>0}
$$

The weight gradients are $X^T D_1$ and $H^T D_2$. Summing each column of $D_1$ and $D_2$ gives the bias gradients. After each batch we subtract the learning rate times each gradient from its parameter.

## Model checks

We compared all 43 parameter gradients of a 4–5–3 network with central differences using a step of $10^{-5}$. All passed within an absolute tolerance of $10^{-8}$. The 57–64–10 network also fit all 30 clips in a small training batch (three per genre) after 300 updates at a learning rate of 0.1. The final batch loss was 0.0158.

## Training and early stopping

Training uses mini-batches and measures cross-entropy on the training and validation sets after every epoch. Early stopping keeps copies of all four parameter arrays whenever validation loss reaches a new minimum. Training stops after the selected patience number of epochs without a new minimum, then restores the best copies. The non-stopping run uses the same initialization, batch order and settings for comparison.

## Hyperparameter experiments and results

Experiments use validation accuracy to select the learning rate, batch size, hidden layer width and patience. The test set is evaluated once after selection.

| Learning rate | Batch size | Hidden units | Patience | Best epoch | Validation accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 32 | 64 | 12 | 209 | 74.67% |
| 0.03 | 32 | 64 | 12 | 73 | 76.00% |
| 0.01 | 16 | 64 | 12 | 107 | 76.00% |
| 0.01 | 32 | 32 | 12 | 300 | 76.67% |
| 0.01 | 32 | 128 | 12 | 209 | 76.00% |
| 0.01 | 32 | 128 | 6 | 188 | 78.00% |
| 0.01 | 32 | 128 | 24 | 238 | 78.00% |

The selected setting was learning rate 0.01, batch size 32, 128 hidden units and patience 6. The validation accuracy tied with patience 24; patience 6 was selected because it stopped sooner. Training stopped at epoch 194 and restored the parameters from epoch 188. The loss curves are in `plots/loss_comparison.png`; both runs used the same initial parameters and batch order, and the run without early stopping continued to epoch 300.

## Final evaluation and comparison

The selected network reached 69.33% accuracy on the 150-clip test split. The Lab 3 Part A report gives 76.00% test accuracy for softmax regression, a difference of 6.67 percentage points in favor of softmax. The Part A report does not identify the test clips, and its split procedure is not shown to match the per-genre split used here, so this accuracy difference is descriptive rather than a controlled head-to-head comparison. A matched comparison would require evaluating both models on the same clip indices.

On this split, the neural network did not outperform the linear classifier. Its additional hidden layer may need more careful tuning or more data to generalize better; this experiment provides no evidence that the extra capacity helped test accuracy.
