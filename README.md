# Machine Learning Algorithms from Scratch

Linear regression, logistic regression and a small neural network built with NumPy only (no scikit-learn inside the algorithms), then checked against scikit-learn.

## Why I built this
Libraries hide what happens inside `model.fit()`. I built the algorithms myself to understand what a model, a loss function, gradient descent and backpropagation really are.

## 1. Linear regression

**What it does:** predicts a number with `prediction = X @ w + b`. The weights `w` and `b` are learned with gradient descent.

**How it works (in my own words):**
1. Start with weights at zero.
2. Predict, and measure the error with Mean Squared Error (the average of squared errors).
3. Calculate the gradient (the slope of the loss). It tells which direction makes the loss bigger.
4. Move the weights a small step in the opposite direction: `w = w - learning_rate * gradient`. Repeat many times.

**Test on synthetic data** (true values: w = 3, b = 5):

| | w | b |
|---|---|---|
| My model | [your w] | [your b] |
| scikit-learn | [sklearn w] | [sklearn b] |

My weights match scikit-learn to [number] decimal places, so the implementation is correct.

![Loss curve](reports/figures/01_loss_curve.png)
*The loss drops quickly and then flattens. It does not reach 0 because the data has noise.*

**Learning rate experiment:**

![Learning rates](reports/figures/01_learning_rates.png)
*lr = 0.001: the loss falls very slowly (steps too small). lr = 0.1: fast and stable. lr = 1.5: the loss explodes because each step jumps over the minimum.*

**What I learned:** [one or two sentences, for example: the learning rate controls the step size, and gradient descent is just repeating "predict, measure error, take a small step".]

## 2. Logistic regression

**What it does:** predicts the probability (0 to 1) of a class. It takes `z = X @ w + b` and passes it through the sigmoid function: `p = 1 / (1 + e^(-z))`.

**Loss:** binary cross-entropy. It punishes confident wrong answers very strongly. (Example: saying 99% "churn" when the customer stays gives a huge loss.)

**Gradient:** `dw = (1/n) * X^T @ (p - y)` and `db = (1/n) * sum(p - y)`. It has the same form as linear regression, which is why the code is almost the same.

**Important detail:** the numeric features must be scaled first. Otherwise gradient descent is slow or unstable because the features have very different sizes.

**Easy test:** [describe the toy data] with the decision boundary:

![Decision boundary](reports/figures/02_decision_boundary.png)

**Churn data** (same cleaned data and same train/test split as my churn project):

| | Mine | scikit-learn (`penalty=None`) |
|---|---|---|
| Accuracy | [..] | [..] |
| Precision | [..] | [..] |
| Recall | [..] | [..] |
| F1 | [..] | [..] |
| Training time | [..] | [..] |

The predicted probabilities of both models are almost identical:

![Probabilities](reports/figures/02_probabilities.png)

**Notes:** scikit-learn adds regularization by default, so I turned it off for a fair comparison. [Add what you saw with L2 regularization or mini-batch if you tried them.]

**What I learned:** [for example: why cross-entropy is used instead of MSE for classification, and why scaling matters.]

## 3. Neural network

**Architecture:** input, one hidden layer of [8/16] neurons with [ReLU/sigmoid], one output neuron with sigmoid.

**Forward pass:** push the data through the layers to get a prediction.

## Comparison: scratch vs. scikit-learn

| Algorithm | Dataset | Metric | Mine | scikit-learn |
|---|---|---|---|---|
| Linear regression | Synthetic | w, b | [..] | [..] |
| Logistic regression | Churn | F1 | [..] | [..] |
| Neural network | Churn | F1 | [..] | [..] |

## Bugs I hit and what they taught me
- `NameError: name 'X' is not defined`: the cell that creates the data was not run. Notebook cells must run from top to bottom.
- [Add every real bug you hit and how you fixed it. For example: shape errors, loss going to nan, a sign error in the update.]

## Limitations
- My versions are slower than scikit-learn and are written for learning, not for production.
- I only tested them on [datasets you used].
- [Add anything else that is true.]

## How to run
1. `pip install -r requirements.txt`
2. Run the notebooks in `notebooks/` in order (01, 02, 03).
3. The finished classes are in `src/`.

## Project structure
(copy your real folder tree here)