# MNIST Neural Network From Scratch

A compact machine learning project that implements a multilayer neural network **from scratch using NumPy** for handwritten digit classification on the MNIST/Kaggle Digit Recognizer dataset.

Unlike many beginner projects that rely completely on PyTorch, TensorFlow, or Keras, this project manually implements the main neural-network components:

- parameter initialization
- forward propagation
- ReLU activation
- softmax output layer
- dropout regularization
- one-hot encoding
- backpropagation
- mini-batch gradient descent
- accuracy evaluation

---

## Why this project is effective

This project is small, but it demonstrates strong fundamentals. It shows that the model is not just trained using a high-level library; the learning process itself is implemented step by step.

It is useful for showing understanding of:

- how neural networks represent inputs, hidden layers, and outputs
- how gradients are computed during backpropagation
- how dropout affects training
- how mini-batch training works
- how classification accuracy is evaluated

---

## Model architecture

```text
Input layer: 784 pixels
Hidden layer 1: 128 neurons + ReLU + Dropout
Hidden layer 2: 64 neurons + ReLU + Dropout
Output layer: 10 classes + Softmax
```

---

## Project structure

```text
mnist-neural-network-from-scratch/
├── data/
│   ├── train.csv.zip
│   ├── test.csv.zip
│   ├── sample_submission.csv
│   └── README.md
├── notebooks/
│   └── MNIST_Neural_Network_From_Scratch.ipynb
├── src/
│   ├── data_utils.py
│   └── nn_from_scratch.py
├── results/
│   └── README.md
├── assets/
│   └── README.md
├── requirements.txt
├── .gitignore
└── PROJECT_SUMMARY.md
```

---

## Dataset

The dataset follows the Kaggle Digit Recognizer CSV format:

- `train.csv.zip`: labeled digit images
- `test.csv.zip`: unlabeled test images
- `sample_submission.csv`: Kaggle submission format

Each image is represented as 784 pixel values corresponding to a flattened 28×28 grayscale image.

The training script uses the first 1,000 rows from `train.csv.zip` as a validation set and trains on the remaining rows.

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run the project

```bash
python src/nn_from_scratch.py --epochs 20 --learning-rate 0.1 --batch-size 64 --dropout 0.2
```

The script prints training and validation accuracy after each epoch.

---

## Output

After training, the project saves:

```text
results/scratch_metrics.csv
```

This file contains:

- epoch number
- training accuracy
- validation accuracy

---

## Skills demonstrated

- Neural networks from scratch
- NumPy matrix operations
- Forward propagation
- Backpropagation
- ReLU and softmax activations
- Dropout regularization
- Mini-batch gradient descent
- MNIST digit classification
- Clean GitHub project structure

---

## Suggested GitHub description

```text
MNIST digit classification using a neural network implemented from scratch with NumPy.
```
