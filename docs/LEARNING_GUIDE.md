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

The learning rate controls how large each update is. A rate that is too high can make learning unstable; one that is too low can make it very slow. Set **mini-batch size** to 1 for classic online SGD, or use larger batches to average gradients across multiple examples. **L2 regularization** penalizes large weights and can help reduce overfitting.

Choose a loss function:

- **Mean squared error (MSE)** measures squared differences between predictions and targets.
- **Binary cross-entropy** is designed for binary probability predictions and requires a sigmoid output layer.

Compare the learning curves instead of assuming one optimizer always wins.

## 4. Inspect a prediction

After training, enter input values and run a prediction. The forward propagation inspector shows the weighted sums and activations at each layer. The signal animation highlights the route the information takes.

The decision map is available for two-input, one-output models. Each colored cell represents the model's predicted probability for a point in the input plane.

## 5. Understand evaluation metrics

For datasets with at least 20 rows, NeuroForge makes a deterministic 70% training / 15% validation / 15% test split. The model learns only from the training partition. Validation and test metrics are calculated separately on held-out rows. Tiny built-in logic datasets remain unsplit because four examples cannot provide meaningful held-out evaluation.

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

The two input columns must contain finite numbers. The target must be 0 or 1. A header is optional. The current CSV workflow accepts 2–2000 rows. The built-in **Concentric circles** and **Diagonal** datasets provide 200 reproducible synthetic samples each. Use **Compare optimizers** to train SGD, Momentum, and Adam on the same data and compare their loss and classification scores.

## 8. Compare learning rates

Use **Find a good learning rate** to run a small experiment: it trains SGD, Momentum, and Adam at five learning-rate values around your selected rate. The table ranks the strongest combinations first, using test F1 when a test partition exists. It is a quick search, not a guarantee of the globally best settings.

## 9. Save and reuse models

Use **Export trained model** to save a JSON model. Load that JSON later to run inference, inspect its forward pass, animate signals, or explore a backpropagation step.

Model files contain the architecture, activation names, optimizer/loss configuration, weights, biases, and learning rate. The **My saved work** section also stores models and custom datasets on the computer running the server. Saved items remain in `data/library/` between restarts and can be loaded or deleted from the browser. This is local storage, not cloud synchronization. Optimizer running state is initialized afresh when a model is loaded for further training; the browser currently exports trained parameters for inference and inspection.

## Regression

Open the Regression lab and paste CSV rows in `x1,x2,target` format (at least 10 rows). The output neuron uses a linear activation, so it can predict continuous values instead of probabilities. NeuroForge reports MAE, MSE, RMSE, and R² separately for training, validation, and test partitions. Regression datasets can be saved in the local dataset library.

## Residual networks and image recognition

The binary and regression trainers can use a residual MLP. When adjacent hidden layers have equal widths, a skip connection carries the previous layer values forward, helping information and gradients move through deeper networks. The image recognition lab uses a residual convolutional neural network (CNN) with convolution, batch normalization, residual blocks, and global average pooling. Select a folder containing one subfolder per image class; images are resized to 28×28 grayscale. At least three images per class are required.

CNN training is an optional backend: install it with `python -m pip install -e ".[vision]"`. NeuroForge automatically selects NVIDIA CUDA, Apple MPS, or CPU. The pure-Python MLP engine remains CPU-based. CNN models can be exported as JSON, saved in the local model library, reloaded, and used for image prediction.

## Experiment history and dataset management

Every training run and learning-rate sweep is recorded locally with its task, configuration, evaluation metrics, and sampled learning curve. Open Experiment history to inspect or delete records. Binary, regression, and multi-class CSV datasets plus preprocessed image datasets can be saved and reused from the local library.

## Current scope and limitations

- The main browser trainer uses two input features and one sigmoid output for binary classification. A separate softmax trainer supports generated and custom CSV datasets with 3–10 integer class labels and two input features.
- CNNs currently support small grayscale images resized to 28×28 and at most ten classes. They are intended for learning and small experiments, not large-scale production vision. GPU acceleration applies to the optional PyTorch CNN backend; the pure-Python MLP trainer runs on CPU.
- Built-in datasets are tiny teaching examples, not real-world benchmarks.
- The tabular browser trainers currently use two input features. Binary and regression tasks use one output; multi-class tasks use one softmax output per class.
- The engine is pure Python and intended for learning and small experiments, not large-scale deep learning.
