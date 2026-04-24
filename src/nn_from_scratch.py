"""MNIST neural network implemented from scratch with NumPy.

This script intentionally avoids deep learning frameworks such as PyTorch,
TensorFlow, and Keras. It implements the core neural-network steps manually:

- parameter initialization
- forward propagation
- ReLU activation
- softmax output
- dropout regularization
- cross-entropy gradient
- backpropagation
- mini-batch gradient descent
- accuracy evaluation
"""

import argparse

import numpy as np
import pandas as pd

from data_utils import ensure_results_dir, load_mnist_train


# ----------------------------- Model functions -----------------------------

def initialize_parameters(seed=1):
    """Initialize a 784 -> 128 -> 64 -> 10 neural network."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(size=(128, 784)) * np.sqrt(2.0 / 784)
    b1 = np.zeros((128, 1))
    W2 = rng.normal(size=(64, 128)) * np.sqrt(2.0 / 128)
    b2 = np.zeros((64, 1))
    W3 = rng.normal(size=(10, 64)) * np.sqrt(2.0 / 64)
    b3 = np.zeros((10, 1))
    return W1, b1, W2, b2, W3, b3


def relu(Z):
    return np.maximum(0, Z)


def relu_derivative(Z):
    return Z > 0


def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


def one_hot(Y, num_classes=10):
    encoded = np.zeros((num_classes, Y.size))
    encoded[Y, np.arange(Y.size)] = 1
    return encoded


def forward(X, parameters, dropout_rate=0.2, training=True):
    """Run forward propagation.

    X shape: (784, batch_size)
    """
    W1, b1, W2, b2, W3, b3 = parameters

    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    if training:
        D1 = (np.random.rand(*A1.shape) > dropout_rate).astype(float)
        A1 = (A1 * D1) / (1 - dropout_rate)
    else:
        D1 = np.ones_like(A1)

    Z2 = W2 @ A1 + b2
    A2 = relu(Z2)
    if training:
        D2 = (np.random.rand(*A2.shape) > dropout_rate).astype(float)
        A2 = (A2 * D2) / (1 - dropout_rate)
    else:
        D2 = np.ones_like(A2)

    Z3 = W3 @ A2 + b3
    A3 = softmax(Z3)

    cache = (Z1, A1, D1, Z2, A2, D2, Z3, A3)
    return A3, cache


def backward(X, Y, parameters, cache, dropout_rate=0.2):
    """Run backpropagation manually."""
    _, _, W2, _, W3, _ = parameters
    Z1, A1, D1, Z2, A2, D2, _, A3 = cache
    m = Y.size
    Y_one_hot = one_hot(Y)

    dZ3 = A3 - Y_one_hot
    dW3 = (1 / m) * dZ3 @ A2.T
    db3 = (1 / m) * np.sum(dZ3, axis=1, keepdims=True)

    dA2 = W3.T @ dZ3
    dA2 = (dA2 * D2) / (1 - dropout_rate)
    dZ2 = dA2 * relu_derivative(Z2)
    dW2 = (1 / m) * dZ2 @ A1.T
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    dA1 = W2.T @ dZ2
    dA1 = (dA1 * D1) / (1 - dropout_rate)
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = (1 / m) * dZ1 @ X.T
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1, dW2, db2, dW3, db3


def update_parameters(parameters, gradients, learning_rate):
    W1, b1, W2, b2, W3, b3 = parameters
    dW1, db1, dW2, db2, dW3, db3 = gradients

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W3 -= learning_rate * dW3
    b3 -= learning_rate * db3

    return W1, b1, W2, b2, W3, b3


def predict(X, parameters):
    probabilities, _ = forward(X, parameters, training=False)
    return np.argmax(probabilities, axis=0)


def accuracy(predictions, labels):
    return np.mean(predictions == labels)


# ----------------------------- Training loop -----------------------------

def train(x_train, y_train, x_val, y_val, epochs, learning_rate, batch_size, dropout_rate):
    parameters = initialize_parameters()
    m = y_train.shape[0]
    history = []

    # This implementation uses features as columns: (784, m)
    X_train = x_train.T
    X_val = x_val.T

    for epoch in range(1, epochs + 1):
        permutation = np.random.permutation(m)
        X_shuffled = X_train[:, permutation]
        y_shuffled = y_train[permutation]

        for start in range(0, m, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[:, start:end]
            y_batch = y_shuffled[start:end]

            _, cache = forward(X_batch, parameters, dropout_rate=dropout_rate, training=True)
            gradients = backward(X_batch, y_batch, parameters, cache, dropout_rate=dropout_rate)
            parameters = update_parameters(parameters, gradients, learning_rate)

        train_acc = accuracy(predict(X_train, parameters), y_train)
        val_acc = accuracy(predict(X_val, parameters), y_val)
        history.append({"epoch": epoch, "train_accuracy": train_acc, "validation_accuracy": val_acc})
        print(f"Epoch {epoch:02d} | Train Accuracy: {train_acc:.4f} | Validation Accuracy: {val_acc:.4f}")

    return parameters, pd.DataFrame(history)


def main():
    parser = argparse.ArgumentParser(description="Train an MNIST neural network from scratch using NumPy.")
    parser.add_argument("--train-path", default="data/train.csv.zip")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    x_train, y_train, x_val, y_val = load_mnist_train(args.train_path)
    _, history = train(
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        dropout_rate=args.dropout,
    )

    output_dir = ensure_results_dir()
    output_path = output_dir / "scratch_metrics.csv"
    history.to_csv(output_path, index=False)
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
