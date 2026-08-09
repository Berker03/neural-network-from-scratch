import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import dump


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


class MLP:
    def __init__(self, n_inputs, n_hidden_nodes, n_outputs):
        # Initialize input-to-hidden weights and biases
        std_input_hidden = np.sqrt(1.0 / n_inputs)

        self.weights_input_to_hidden = np.random.normal(
            0,
            std_input_hidden,
            (n_inputs, n_hidden_nodes),
        )

        self.bias_hidden = np.random.normal(
            0,
            std_input_hidden,
            (1, n_hidden_nodes),
        )

        # Initialize hidden-to-output weights and biases
        std_hidden_output = np.sqrt(1.0 / n_hidden_nodes)

        self.weights_hidden_to_output = np.random.normal(
            0,
            std_hidden_output,
            (n_hidden_nodes, n_outputs),
        )

        self.bias_output = np.random.normal(
            0,
            std_hidden_output,
            (1, n_outputs),
        )

        # Initialize momentum terms
        self.input_to_hidden_momentum = np.zeros(
            (n_inputs, n_hidden_nodes)
        )

        self.hidden_to_output_momentum = np.zeros(
            (n_hidden_nodes, n_outputs)
        )

        self.bias_hidden_momentum = np.zeros(
            (1, n_hidden_nodes)
        )

        self.bias_output_momentum = np.zeros(
            (1, n_outputs)
        )

    def forward_pass(self, inputs):
        self.hidden_layer_input = (
            np.dot(inputs, self.weights_input_to_hidden)
            + self.bias_hidden
        )

        self.hidden_layer_output = sigmoid(
            self.hidden_layer_input
        )

        self.output_layer_input = (
            np.dot(
                self.hidden_layer_output,
                self.weights_hidden_to_output,
            )
            + self.bias_output
        )

        self.output = sigmoid(
            self.output_layer_input
        )

        return self.output

    def backward_pass(
        self,
        inputs,
        target,
        learning_rate,
        momentum_coefficient,
        lambda_reg,
    ):
        # Output layer error
        error_output_layer = target - self.output

        delta_output = (
            error_output_layer
            * sigmoid_derivative(self.output)
        )

        # Hidden layer error
        error_hidden_layer = delta_output.dot(
            self.weights_hidden_to_output.T
        )

        delta_hidden = (
            error_hidden_layer
            * sigmoid_derivative(
                self.hidden_layer_output
            )
        )

        # Weight updates with weight decay
        weight_hidden_to_output_update = learning_rate * (
            self.hidden_layer_output.T.dot(delta_output)
            - lambda_reg * self.weights_hidden_to_output
        )

        weight_input_to_hidden_update = learning_rate * (
            inputs.T.dot(delta_hidden)
            - lambda_reg * self.weights_input_to_hidden
        )

        # Bias updates
        bias_output_update = learning_rate * np.sum(
            delta_output,
            axis=0,
            keepdims=True,
        )

        bias_hidden_update = learning_rate * np.sum(
            delta_hidden,
            axis=0,
            keepdims=True,
        )

        # Apply updates with momentum
        self.weights_input_to_hidden += (
            weight_input_to_hidden_update
            + momentum_coefficient
            * self.input_to_hidden_momentum
        )

        self.weights_hidden_to_output += (
            weight_hidden_to_output_update
            + momentum_coefficient
            * self.hidden_to_output_momentum
        )

        self.bias_hidden += (
            bias_hidden_update
            + momentum_coefficient
            * self.bias_hidden_momentum
        )

        self.bias_output += (
            bias_output_update
            + momentum_coefficient
            * self.bias_output_momentum
        )

        # Store updates for momentum
        self.input_to_hidden_momentum = (
            weight_input_to_hidden_update
        )

        self.hidden_to_output_momentum = (
            weight_hidden_to_output_update
        )

        self.bias_hidden_momentum = (
            bias_hidden_update
        )

        self.bias_output_momentum = (
            bias_output_update
        )

    def train(
        self,
        inputs,
        target,
        learning_rate=0.1,
        momentum_coefficient=0.9,
        n_iterations=7100,
    ):
        mse_values = []

        prev_mse = float("inf")
        adjustment_frequency = 1000
        lambda_reg_start = 0.01

        for epoch in range(n_iterations):
            lambda_reg = lambda_reg_start / (
                learning_rate * (epoch + 1)
            )

            # Save current state in case Bold Driver needs rollback
            weights_input_to_hidden_prior = np.copy(
                self.weights_input_to_hidden
            )

            weights_hidden_to_output_prior = np.copy(
                self.weights_hidden_to_output
            )

            bias_hidden_prior = np.copy(
                self.bias_hidden
            )

            bias_output_prior = np.copy(
                self.bias_output
            )

            # Sequential training
            for i in range(inputs.shape[0]):
                input_sample = inputs[i:i + 1]
                target_sample = target[i:i + 1]

                self.forward_pass(input_sample)

                self.backward_pass(
                    input_sample,
                    target_sample,
                    learning_rate,
                    momentum_coefficient,
                    lambda_reg,
                )

            # Calculate training MSE
            output = self.forward_pass(inputs)

            mse = np.mean(
                (target - output) ** 2
            )

            mse_values.append(mse)

            # Bold Driver learning-rate adjustment
            if epoch % adjustment_frequency == 0:
                if mse > prev_mse * 1.04:
                    learning_rate *= 0.7

                    learning_rate = max(
                        learning_rate,
                        0.01,
                    )

                    # Roll back model state
                    self.weights_input_to_hidden = (
                        weights_input_to_hidden_prior
                    )

                    self.weights_hidden_to_output = (
                        weights_hidden_to_output_prior
                    )

                    self.bias_hidden = (
                        bias_hidden_prior
                    )

                    self.bias_output = (
                        bias_output_prior
                    )

                elif mse < prev_mse:
                    learning_rate *= 1.05

                    learning_rate = min(
                        learning_rate,
                        0.5,
                    )

            prev_mse = mse

            if epoch % 100 == 0:
                print(
                    f"Epoch {epoch}, "
                    f"MSE: {mse}, "
                    f"Learning Rate: {learning_rate}"
                )

        return mse_values


# Load training data
X_train_scaled = pd.read_csv(
    "../data/preprocessed/X_train_scaled.csv"
).values

y_train_scaled = pd.read_csv(
    "../data/preprocessed/y_train_scaled.csv"
).values


# Selected network configuration
n_inputs = X_train_scaled.shape[1]
n_hidden_nodes = 6
n_outputs = 1


# Create MLP
mlp = MLP(
    n_inputs,
    n_hidden_nodes,
    n_outputs,
)


# Train selected model for 7100 epochs
mse_values = mlp.train(
    X_train_scaled,
    y_train_scaled,
    learning_rate=0.1,
    momentum_coefficient=0.9,
    n_iterations=7100,
)


# Save trained model
dump(
    mlp,
    "mlp_model.joblib",
)


# Plot training MSE
plt.figure(figsize=(10, 6))

plt.plot(
    mse_values,
    label="Training MSE",
)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Training MSE Over Time")

plt.legend()
plt.show()