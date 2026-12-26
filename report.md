# Music genre classification

| Student name | Student ID |
| --- | --- |
| Ahmed Sherif Abdelmoneim Abdelhameed | 23010197 |
| Ahmed Sherif Abdelmoneim Ali | 23010199 |

## Data

We used the 1,000 clips in `features_30_sec.csv`, with 57 numeric features per clip and ten genre labels. We used `train_test_split` with stratification and random state 42: first 70% training and 30% remaining, then split the remainder equally into validation and test. This gives 700 training, 150 validation and 150 test clips. Each feature was standardized using only the training mean and standard deviation.

## Network

The selected network has 57 inputs, 256 ReLU hidden units and 10 softmax outputs. For input batch $X$:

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

For L2 regularization, we add $\lambda W$ to each weight gradient and leave the bias gradients alone. We use plain cross-entropy for both loss curves and for early stopping.

## Model checks

Central-difference checks passed for all 43 parameters of a 4–5–3 network, with absolute tolerance $10^{-8}$. On the updated split, the 57–64–10 network fit a batch of 30 training clips (three per genre) in 300 updates at learning rate 0.1; its final loss was 0.0125.

## Hyperparameter tuning

We first tested all 24 combinations of learning rate {0.01, 0.03}, batch size {16, 32}, hidden units {32, 64, 128} and patience {12, 24}, with a 1,000 epoch limit. All runs stopped before reaching the limit. The selected model maximized validation accuracy; ties were resolved by lower validation loss.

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

The first search reached 80% validation accuracy with 128 hidden units, a learning rate of 0.03, batch size 16 and patience 12.

We kept the batch size and patience fixed and ran a second grid with four learning rates, two hidden widths and three L2 strengths. One setting repeated the first search, giving 47 distinct configurations across both rounds.

| Learning rate | Hidden units | Validation accuracy, L2 = 0 | L2 = 0.001 | L2 = 0.003 |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 128 | 77.33% | 78.67% | 79.33% |
| 0.02 | 256 | 80.67% | 80.67% | 82.00% |
| 0.03 | 128 | 80.00% | 80.00% | 78.67% |
| 0.03 | 256 | 80.67% | 80.00% | 83.33% |
| 0.04 | 128 | 78.67% | 80.67% | 80.00% |
| 0.04 | 256 | 82.00% | 82.67% | 82.67% |
| 0.05 | 128 | 79.33% | 78.67% | 80.67% |
| 0.05 | 256 | 81.33% | 82.00% | 84.00% |

With 256 hidden units and a learning rate of 0.05, adding L2 at 0.003 raised validation accuracy from 81.33% to 84.00% (126/150). We chose this model based on validation accuracy.

## Training curves

![Loss curves](plots/loss_comparison.png)

Both runs started with the same weights and used the same batch order. Validation loss reached its minimum of 0.57478 at epoch 73. After 12 epochs without improvement, training stopped at epoch 85 and we restored the weights and biases from epoch 73. In the full run, training loss kept falling while validation loss rose to about 0.63.

## Test results and comparison

| Model | Correct predictions | Test accuracy |
| --- | ---: | ---: |
| Part A softmax regression | 114/150 | 76.00% |
| Original network | 110/150 | 73.33% |
| Network with 256 hidden units and L2 | 111/150 | 74.00% |

The original test score was already known before the second search. We used validation results to choose the new settings and evaluated the selected model on the same test split. The gain of six correct predictions on validation translated to one extra correct prediction on test. Softmax regression still classified three more test clips correctly.

## PyTorch comparison

We trained the same 57–256–10 network in PyTorch using the same split, initial weights and mini-batch order. We used SGD with a learning rate of 0.05, batches of 16 and L2 regularization of 0.003 on the weights. PyTorch's cross-entropy loss takes the output logits directly.

| Implementation | Validation accuracy | Test accuracy |
| --- | ---: | ---: |
| NumPy | 84.00% | 74.00% |
| PyTorch | 84.00% | 74.00% |

Both runs stopped at epoch 85 after 12 epochs without improvement and restored the weights from epoch 73. They predicted the same genre for all 150 test clips, including the 39 they misclassified.
