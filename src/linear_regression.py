import numpy as np


class LinearRegressionScratch:
    """Linear regression trained with gradient descent (NumPy only)."""

    def __init__(self, learning_rate=0.1, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.w = None
        self.b = 0.0
        self.losses = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)   # start with zero weights
        self.b = 0.0
        self.losses = []

        for _ in range(self.n_iterations):
            predictions = X @ self.w + self.b          # predictions
            errors = predictions - y                   # errors
            loss = np.mean(errors ** 2)                # MSE loss
            self.losses.append(loss)

            dw = (2 / n_samples) * (X.T @ errors)      # gradient for w
            db = (2 / n_samples) * np.sum(errors)      # gradient for b

            self.w = self.w - self.lr * dw             # update
            self.b = self.b - self.lr * db

    def predict(self, X):
        return X @ self.w + self.b