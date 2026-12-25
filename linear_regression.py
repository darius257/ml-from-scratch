import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Made-up data: the true line is y = 3x + 5, plus random noise
np.random.seed(0)
m = 50
X = np.random.rand(1, m) * 4            # shape (1, m)
Y = 3 * X + 5 + np.random.randn(1, m)   # shape (1, m)


def train(X, Y, alpha=0.1, steps=1000):
    n_x, m = X.shape
    w = np.zeros((n_x, 1))
    b = 0.0
    costs = []
    for i in range(steps):
        # Y_hat, the guesses (no sigmoid)
        Y_hat = np.dot(w.T, X) + b
        #  J = sum of (Y_hat - Y) squared, divided by 2m
        J = np.sum((Y_hat - Y)**2) / (2 * m)
        costs.append(J)
        # dZ, dw and db
        dz = Y_hat - Y
        dw = np.dot(X, dz.T) / m
        db = np.sum(dz) / m
        # update w and b
        w = w - alpha * dw
        b = b - alpha * db
    return w, b, costs


w, b, costs = train(X, Y)
print("first cost", round(costs[0], 3), "last cost", round(costs[-1], 3))
print("w", round(w[0, 0], 3), "b", round(b, 3))
print("numpy says", np.polyfit(X[0], Y[0], 1).round(3))

os.makedirs("results", exist_ok=True)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(costs[:100])
left.set_xlabel("Step")
left.set_ylabel("Cost J")
line_x = np.array([0, 4])
right.scatter(X[0], Y[0])
right.plot(line_x, w[0, 0] * line_x + b, color="red")
right.set_xlabel("x")
right.set_ylabel("y")
plt.tight_layout()
plt.savefig("results/linear_regression.png", dpi=150)