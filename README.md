## 1. Linear regression

**What it does:** predicts a number with `prediction = X @ w + b`. The weights `w` and `b` are learned with gradient descent.

**How it works:**
1. Start with the weights at zero.
2. Predict, and measure the error with Mean Squared Error (the average of the squared errors).
3. Calculate the gradient (the slope of the loss). It points in the direction that makes the loss bigger.
4. Move the weights a small step the other way: `w = w - learning_rate * gradient`. Repeat 1000 times.

**Test on synthetic data** (200 points, true values w = 3 and b = 5, plus noise):

| | w | b |
|---|---|---|
| My model | 2.95940766 | 5.00880274101 |
| scikit-learn | 2.95940766 | 5.00880274011 |

My weights match scikit-learn to at least 8 decimal places, so the implementation is correct. The weights are not exactly 3 and 5 because the data has noise: both models find the best line for these 200 noisy points.

![Loss curve](reports/figures/01_loss_curve.png)

*The loss drops quickly and then flattens. It does not reach 0 because of the noise in the data.*

**Learning rate experiment:**

![Learning rates](reports/figures/01_learning_rates.png)

*With lr = 0.001 the loss barely moves in 100 iterations (steps too small). With lr = 0.1 it drops in about 15 iterations and stays flat. With lr = 1.5 the loss explodes: each step jumps over the minimum and lands higher on the other side, so the error doubles every step.*

**What I learned:** gradient descent is just repeating "predict, measure the error, take a small step downhill". The learning rate controls the step size, and a step that is too big does not just slow training, it breaks it.