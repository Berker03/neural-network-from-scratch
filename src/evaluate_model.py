from joblib import load
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_final_model import MLP


# Load the trained MLP model
mlp = load("mlp_model.joblib")


def destandardize(data, min_val, max_val):
    return min_val + (max_val - min_val) * ((data - 0.1) / 0.8)


# Load scaled test data
X_test_scaled = pd.read_csv(
    "../data/preprocessed/X_test_scaled.csv"
).values

y_test_scaled = pd.read_csv(
    "../data/preprocessed/y_test_scaled.csv"
).values.ravel()


# Generate predictions for the scaled test set
y_pred_scaled = mlp.forward_pass(X_test_scaled)


# De-standardize predictions and actual values
y_min = 0.406
y_max = 880.582

y_pred = destandardize(
    y_pred_scaled,
    y_min,
    y_max,
)

y_test = destandardize(
    y_test_scaled,
    y_min,
    y_max,
)

y_pred = y_pred.ravel()


def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(
        np.mean(
            (y_true - y_pred) ** 2
        )
    )

    msre = np.mean(
        (
            (y_true - y_pred) / y_true
        ) ** 2
    )

    ce = 1 - (
        np.sum(
            (y_true - y_pred) ** 2
        )
        / np.sum(
            (
                y_true
                - np.mean(y_true)
            ) ** 2
        )
    )

    r = np.corrcoef(
        y_true,
        y_pred,
    )[0, 1]

    return rmse, msre, ce, r


rmse, msre, ce, r = calculate_metrics(
    y_test,
    y_pred,
)

print(
    f"RMSE: {rmse}\n"
    f"MSRE: {msre}\n"
    f"CE: {ce}\n"
    f"R: {r}"
)


# Scatter plot of observed vs predicted values
plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5,
    label="Model Predictions",
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "k--",
    lw=2,
    label="Ideal",
)

plt.xlabel("Observed Values")
plt.ylabel("Predicted Values")
plt.title("Observed vs. Predicted Values")

plt.legend()
plt.show()