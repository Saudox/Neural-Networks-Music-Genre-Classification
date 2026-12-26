# Music genre classification

## Data

We used the 1,000 clips in `features_30_sec.csv`, with 57 numeric features per clip and ten genre labels. We used `train_test_split` with stratification and random state 42: first 70% training and 30% remaining, then split the remainder equally into validation and test. This gives 700 training, 150 validation and 150 test clips. Each feature was standardized using only the training mean and standard deviation.

## Network

The selected network has 57 inputs, 128 ReLU hidden units and 10 softmax outputs. For input batch $X$:

$$
H = \max(0, XW_1 + b_1), \qquad P = \mathrm{softmax}(HW_2 + b_2).
$$

Each row of $P$ gives the genre probabilities for one clip. The largest logit is subtracted before exponentiation to keep the softmax computation stable.

## Backpropagation

For a batch of $m$ clips, the mean cross-entropy is

$$
L = -\frac{1}{m} \sum_{i=1}^{m} \log P_{i,y_i}.
$$

The gradient at the output is $D_2=(P-Y)/m$. We backpropagate it through $W_2$, set gradients to zero for inactive ReLU units, and update both weight matrices and biases using mini-batch gradient descent.

## Model checks

Central-difference checks passed for all 43 parameters of a 4–5–3 network, with absolute tolerance $10^{-8}$. On the updated split, the 57–64–10 network fit a batch of 30 training clips (three per genre) in 300 updates at learning rate 0.1; its final loss was 0.0125.

## Hyperparameter tuning

We tested all 24 combinations of learning rate {0.01, 0.03}, batch size {16, 32}, hidden units {32, 64, 128} and patience {12, 24}, with a 1,000 epoch limit. All runs stopped before reaching the limit. The selected model maximized validation accuracy; ties were resolved by lower validation loss.

| Learning rate | Batch | Hidden | Patience | Best epoch | Validation accuracy | Validation loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 16 | 32 | 12 | 151 | 76.00% | 0.68393 |
| 0.01 | 16 | 32 | 24 | 151 | 76.00% | 0.68393 |
| 0.01 | 16 | 64 | 12 | 113 | 74.00% | 0.76995 |
| 0.01 | 16 | 64 | 24 | 113 | 74.00% | 0.76995 |
| 0.01 | 16 | 128 | 12 | 151 | 79.33% | 0.67654 |
| 0.01 | 16 | 128 | 24 | 151 | 79.33% | 0.67654 |
| 0.01 | 32 | 32 | 12 | 305 | 74.67% | 0.69133 |
| 0.01 | 32 | 32 | 24 | 305 | 74.67% | 0.69133 |
| 0.01 | 32 | 64 | 12 | 232 | 74.00% | 0.77026 |
| 0.01 | 32 | 64 | 24 | 232 | 74.00% | 0.77026 |
| 0.01 | 32 | 128 | 12 | 282 | 79.33% | 0.67984 |
| 0.01 | 32 | 128 | 24 | 296 | 79.33% | 0.67944 |
| 0.03 | 16 | 32 | 12 | 42 | 76.00% | 0.68592 |
| 0.03 | 16 | 32 | 24 | 55 | 76.00% | 0.68140 |
| 0.03 | 16 | 64 | 12 | 37 | 73.33% | 0.77098 |
| 0.03 | 16 | 64 | 24 | 37 | 73.33% | 0.77098 |
| 0.03 | 16 | 128 | 12 | 55 | 80.00% | 0.67012 |
| 0.03 | 16 | 128 | 24 | 55 | 80.00% | 0.67012 |
| 0.03 | 32 | 32 | 12 | 112 | 76.67% | 0.68343 |
| 0.03 | 32 | 32 | 24 | 112 | 76.67% | 0.68343 |
| 0.03 | 32 | 64 | 12 | 73 | 74.00% | 0.77022 |
| 0.03 | 32 | 64 | 24 | 73 | 74.00% | 0.77022 |
| 0.03 | 32 | 128 | 12 | 111 | 78.00% | 0.67546 |
| 0.03 | 32 | 128 | 24 | 111 | 78.00% | 0.67546 |

The selected setting was learning rate 0.03, batch size 16, 128 hidden units and patience 12. It reached 80.00% validation accuracy and 0.67012 validation loss. The patience 24 run had the same validation result; patience 12 was selected because it stopped sooner.

## Training curves

![Loss curves](plots/loss_comparison.png)

Both curves use the selected settings, the same initialization and the same batch order. Without early stopping, training loss continues to fall while validation loss rises after its minimum, showing overfitting. Early stopping stopped at epoch 67 and restored the best parameters from epoch 55. Here it helped avoid continued overfitting and kept the best validation checkpoint.

## Test results and comparison

The selected network achieved 73.33% test accuracy on the 150 test clips. Part A softmax regression achieved 76.00% on the same split, so softmax was higher by 2.67 percentage points. The neural network had higher validation accuracy, but that did not carry through to the test set.

## Conclusion

The NumPy network passed its gradient and small-batch checks and reached 80.00% validation accuracy. With this split and search grid, it did not beat Part A softmax on the test set. Early stopping was useful because validation loss began worsening while training loss kept decreasing.
