# NeuroForge Learning Guide

This guide explains the browser laboratory in the order you should use it. You do not need to know the maths before experimenting.

## 1. Start with a built-in dataset

Run:

```bash
python -m neuroforge.server
```

Open http://127.0.0.1:8000. Start with XOR, keep the default network, and press **Train network**.

- **XOR** returns 1 when the two inputs are different.
- **AND** returns 1 only when both inputs are 1.
- **OR** returns 1 when at least one input is 1.

XOR is the interesting one: a single straight decision boundary cannot separate its two classes.

## 2. Understand the network

A network is a sequence of layers. Each connection has a weight, and each neuron has a bias.

For one neuron:

`z = (w_1 x_1 + w_2 x_2 + ... + b)`

The activation function transforms `z` into the neuron's output. Try sigmoid, tanh, ReLU, and linear in the experiment controls.

## 3. Train and compare optimizers

Choose an optimizer:

- **SGD** applies the current gradient directly.
- **Momentum** combines the current gradient with a moving direction from previous updates.
- **Adam** adapts update sizes using moving averages of gradients and squared gradients.

The learning rate controls how large each update is. A rate that is too high can make learning unstable; one that is too low can make it very slow.

Choose a loss function:

- **Mean squared error (MSE)** measures squared differences between predictions and targets.
- **Binary cross-entropy** is designed for binary probability predictions and requires a sigmoid output layer.

Compare the learning curves instead of assuming one optimizer always wins.

## 4. Inspect a prediction

After training, enter input values and run a prediction. The forward propagation inspector shows the weighted sums and activations at each layer. The signal animation highlights the route the information takes.

The decision map is available for two-input, one-output models. Each colored cell represents the model's predicted probability for a point in the input plane.

## 5. Understand evaluation metrics

NeuroForge reports metrics using the dataset used for training. These are useful for checking whether the model learned the examples, but they are **not a substitute for evaluation on unseen data**.

- **Accuracy:** fraction of classifications that are correct.
- **Precision:** of the positive predictions, how many were correct?
- **Recall:** of the actual positive examples, how many were found?
- **F1:** harmonic mean of precision and recall.
- **TP / TN / FP / FN:** true positives, true negatives, false positives, and false negatives.

A model can memorize its training examples and still perform poorly on new data. Treat training metrics as a first diagnostic, not proof of generalization.

## 6. Explore backpropagation

The backpropagation playground performs one learning step on a chosen input and target. It displays the prediction before the update, loss, error signals, gradients, and before/after weights.

The basic loop is:

1. Make a prediction.
2. Compare it with the target.
3. Calculate how each parameter contributed to the error.
4. Update the parameters.
5. Repeat across examples and epochs.

## 7. Bring your own data

Custom CSV files use three columns:

```csv
x1,x2,target
0.0,0.0,0
0.0,1.0,1
1.0,0.0,1
1.0,1.0,0
```

The two input columns must contain finite numbers. The target must be 0 or 1. A header is optional. The current CSV workflow accepts 2–2000 rows.

## 8. Save and reuse models

Use **Export trained model** to save a JSON model. Load that JSON later to run inference, inspect its forward pass, animate signals, or explore a backpropagation step.

Model files contain the architecture, activation names, optimizer/loss configuration, weights, biases, and learning rate. Optimizer running state is initialized afresh when a model is loaded for further training; the browser currently exports trained parameters for inference and inspection.

## Current scope and limitations

- The browser trainer currently uses two input features and one sigmoid output for binary classification.
- Built-in datasets are tiny teaching examples, not real-world benchmarks.
- Reported metrics are computed on the training dataset; there is not yet a train/validation/test split.
- The engine is pure Python and intended for learning and small experiments, not large-scale deep learning.
