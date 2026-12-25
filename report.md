# Music genre classification

## Data

We used the 1,000 clips in `features_30_sec.csv`. Removing the filename and length left 57 features per clip. We encoded the ten genres as integers from 0 to 9.

We shuffled each genre separately with seed 42 and assigned 70 clips to training, 15 to validation and 15 to testing. We standardized each feature using its training mean and standard deviation.

## Network

Our starting network has 64 hidden units with ReLU and 10 output units with softmax. For a batch of feature vectors $X$, the forward pass is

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
