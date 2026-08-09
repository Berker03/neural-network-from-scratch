import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


def tanh(x):
    return np.tanh(x)


def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


class MLP:
    def __init__(
        self,
        n_inputs,
        n_hidden_nodes,
        n_outputs,
        activation="sigmoid",
    ):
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

        # Select activation function
        self.activation = (
            sigmoid if activation == "sigmoid" else tanh
        )

        self.activation_derivative = (
            sigmoid_derivative
            if activation == "sigmoid"
            else tanh_derivative
        )

    def forward_pass(self, inputs):
        # Input -> hidden layer
        self.hidden_layer_input = (
            np.dot(inputs, self.weights_input_to_hidden)
            + self.bias_hidden
        )

        self.hidden_layer_output = self.activation(
            self.hidden_layer_input
        )

        # Hidden -> output layer
        self.output_layer_input = (
            np.dot(
                self.hidden_layer_output,
                self.weights_hidden_to_output,
            )
            + self.bias_output
        )

        self.output = self.activation(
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
            * self.activation_derivative(self.output)
        )

        # Hidden layer error
        error_hidden_layer = delta_output.dot(
            self.weights_hidden_to_output.T
        )

        delta_hidden = (
            error_hidden_layer
            * self.activation_derivative(
                self.hidden_layer_output
            )
        )

        # Weight updates including weight decay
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

        # Apply weight and bias updates with momentum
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

        self.bias_hidden_momentum = bias_hidden_update
        self.bias_output_momentum = bias_output_update

    def train(
        self,
        inputs,
        target,
        X_val,
        y_val,
        learning_rate=0.1,
        momentum_coefficient=0.9,
        n_iterations=10000,
        verbose=False,
        activation="sigmoid",
        n_hidden_nodes=0,
        training_mode="batch",
    ):
        prev_mse_training = float("inf")

        # Frequency for Bold Driver learning-rate adjustment
        adjustment_frequency = 1000

        # Starting weight-decay value
        lambda_reg_start = 0.01

        mse_val_history = []

        for epoch in range(n_iterations):

            # Adjust regularization strength over time
            lambda_reg = lambda_reg_start / (
                learning_rate * (epoch + 1)
            )

            # Save current state in case Bold Driver reverts it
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
            if training_mode == "sequential":
                mse_train_epoch = []

                for i in range(inputs.shape[0]):
                    self.forward_pass(
                        inputs[i:i + 1]
                    )

                    self.backward_pass(
                        inputs[i:i + 1],
                        target[i:i + 1],
                        learning_rate,
                        momentum_coefficient,
                        lambda_reg,
                    )

                    mse_train_epoch.append(
                        np.mean(
                            (
                                target[i:i + 1]
                                - self.output
                            ) ** 2
                        )
                    )

                mse_training = np.mean(
                    mse_train_epoch
                )

            # Batch training
            else:
                self.forward_pass(inputs)

                self.backward_pass(
                    inputs,
                    target,
                    learning_rate,
                    momentum_coefficient,
                    lambda_reg,
                )

                mse_training = np.mean(
                    (target - self.output) ** 2
                )

            # Calculate validation MSE
            output_val = self.forward_pass(X_val)

            mse_val = np.mean(
                (y_val - output_val) ** 2
            )

            mse_val_history.append(mse_val)

            # Bold Driver learning-rate adjustment
            if (
                epoch % adjustment_frequency == 0
                and epoch > 0
            ):
                if mse_training > prev_mse_training:

                    # Revert weights and biases
                    self.weights_input_to_hidden = (
                        weights_input_to_hidden_prior
                    )

                    self.weights_hidden_to_output = (
                        weights_hidden_to_output_prior
                    )

                    self.bias_hidden = bias_hidden_prior
                    self.bias_output = bias_output_prior

                    # Reduce learning rate
                    learning_rate *= 0.7

                else:
                    # Increase learning rate
                    learning_rate *= 1.05

                # Keep learning rate in sensible range
                learning_rate = max(
                    min(learning_rate, 0.5),
                    0.01,
                )

            prev_mse_training = mse_training

            # Print progress
            if verbose and (
                epoch % 1000 == 0
                or epoch == n_iterations - 1
            ):
                print(
                    f"Epoch {epoch}, "
                    f"Mode: {training_mode}, "
                    f"Activation: {activation}, "
                    f"Hidden Nodes: {n_hidden_nodes}, "
                    f"Training MSE: {mse_training}, "
                    f"Validation MSE: {mse_val}, "
                    f"Learning Rate: {learning_rate:.4f}"
                )

        return mse_val_history


# Load training data
X_train_scaled = pd.read_csv(
    "../data/preprocessed/X_train_scaled.csv"
).values

y_train_scaled = pd.read_csv(
    "../data/preprocessed/y_train_scaled.csv"
).values

# Load validation data
X_val_scaled = pd.read_csv(
    "../data/preprocessed/X_val_scaled.csv"
).values

y_val_scaled = pd.read_csv(
    "../data/preprocessed/y_val_scaled.csv"
).values


# Network parameters
n_inputs = X_train_scaled.shape[1]
n_outputs = 1

training_modes = [
    "sequential",
    "batch",
]

activation_functions = [
    "sigmoid",
    "tanh",
]

# 3-12 hidden nodes = 10 possibilities
hidden_nodes_range = range(3, 13)

results = []


# Test all 40 combinations:
# 2 training modes × 2 activation functions × 10 hidden-node sizes
for mode in training_modes:

    for activation in activation_functions:

        for n_hidden_nodes in hidden_nodes_range:

            mlp = MLP(
                n_inputs,
                n_hidden_nodes,
                n_outputs,
                activation,
            )

            mse_val_history = mlp.train(
                X_train_scaled,
                y_train_scaled,
                X_val_scaled,
                y_val_scaled,
                learning_rate=0.1,
                momentum_coefficient=0.9,
                n_iterations=10000,
                verbose=True,
                activation=activation,
                n_hidden_nodes=n_hidden_nodes,
                training_mode=mode,
            )

            final_mse_val = mse_val_history[-1]

            results.append(
                {
                    "Mode": mode,
                    "Activation": activation,
                    "Hidden Nodes": n_hidden_nodes,
                    "Final Validation MSE": final_mse_val,
                    "MSE History": mse_val_history,
                }
            )

            # Plot validation MSE
            plt.plot(
                mse_val_history,
                label=(
                    f"{mode}, {activation}, "
                    f"{n_hidden_nodes} nodes"
                ),
            )


plt.xlabel("Epoch")
plt.ylabel("Validation MSE")

plt.title(
    "Validation MSE over Training "
    "for Different Configurations"
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize="small",
    title="Configurations",
)

plt.tight_layout()
plt.show()


# Display summary table
df_results = pd.DataFrame(results).drop(
    columns=["MSE History"]
)

print(
    df_results.to_string(index=False)
)