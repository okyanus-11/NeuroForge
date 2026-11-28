# NeuroForge

**An interactive, from-scratch neural network laboratory.**

NeuroForge is a learning-focused project for building, training, and visualizing artificial neural networks. It makes the inner workings of machine learning visible instead of hiding them behind a framework.

## Current status

🚧 Active development — the browser laboratory now supports classification, regression, and small image-classification experiments.

### Features
- Fully connected feed-forward neural networks implemented in pure Python.
- Regression with continuous predictions and MAE, MSE, RMSE, and R² evaluation.
- Residual MLP skip connections and a residual CNN image classifier.
- Optional PyTorch image training with automatic CUDA, Apple MPS, or CPU device selection.
- Automatic persistent experiment history for training runs and hyperparameter sweeps.
- Persistent binary, regression, multi-class, and image dataset collections.
- A separate softmax-based multi-class trainer with categorical cross-entropy, custom CSV input, class probabilities, and per-class confusion matrices (3–10 classes).
- Forward propagation and backpropagation.
- Sigmoid, tanh, ReLU, and linear activation functions.
- Mean squared error and binary cross-entropy loss.
- SGD, Momentum, and Adam optimizers with configurable learning rates.
- Mini-batch gradient descent and configurable L2 weight regularization.
- Deterministic train/validation/test splits for datasets with at least 20 rows.
- Separate held-out validation and test classification metrics.
- Synthetic concentric-circle and diagonal-boundary datasets.
- One-click optimizer comparison experiments across SGD, Momentum, and Adam.
- Bounded hyperparameter sweeps across three optimizers and five learning-rate candidates.
- Persistent local library for saving, loading, and deleting custom datasets and trained models.
- Reproducible initialization and training.
- Export and restore trained models as validated JSON files.
- Interactive browser UI with network architecture visualization.
- Editable multi-hidden-layer architectures (up to five hidden layers).
- Selectable hidden-layer activations: sigmoid, tanh, ReLU, and linear.
- Import custom binary-classification datasets from CSV (two inputs and one target).
- Export trained models as portable JSON.
- Import saved models and run predictions on new input values.
- Inspect forward propagation with layer-by-layer weighted sums and neuron activations.
- Animate signals moving through the network, layer by layer.
- Visualize 2D binary-classification decision boundaries with training samples overlaid.
- Explore one backpropagation step, including error signals and before/after weight values.
- Live learning curve, training-set accuracy, precision, recall, F1 score, confusion counts, and per-sample predictions.
- Built-in XOR, AND, and OR datasets.
- Automated tests and GitHub Actions CI.

## Run NeuroForge

Requires Python 3.10 or newer. The core MLP laboratory uses only the Python standard library.

For CNN image recognition, install the optional PyTorch backend after cloning:

```bash
git clone https://github.com/okyanus-11/NeuroForge.git
cd NeuroForge
python -m pip install -e ".[vision]"
python -m neuroforge.server
```

Open **http://127.0.0.1:8000** in your browser.

Saved datasets, models, and experiment records are stored locally in `data/library/` on the machine running the server. Use **My saved work** and **Experiment history** to save, load, inspect, and delete them. Each training run records its settings, metrics, learning curve, and trained model. They are not uploaded to a cloud service. The **Find a good learning rate** experiment tests 15 optimizer/rate combinations and ranks them by held-out F1 when a held-out partition exists.

For custom datasets, select **Custom CSV dataset** and upload or paste a CSV with three columns: `x1,x2,target`. Include a header row if desired. Each target must be `0` or `1`, and the file can contain 2–2000 data rows. Datasets with at least 20 rows are split reproducibly into 70% training, 15% validation, and 15% test partitions. Tiny teaching datasets remain whole because splitting four examples would make evaluation meaningless.

To run the terminal XOR demonstration:

```bash
python -m neuroforge.demo
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## Learn the laboratory

See the [Learning Guide](docs/LEARNING_GUIDE.md) for a guided tour of datasets, optimizers, loss functions, evaluation metrics, explainability tools, and current limitations.

## Use the engine in Python

```python
from neuroforge import NeuralNetwork

network = NeuralNetwork(
    layer_sizes=[2, 4, 1],
    activations=["sigmoid", "sigmoid"],
    learning_rate=0.8,
    seed=7,
)

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
targets = [[0], [1], [1], [0]]

history = network.train(inputs, targets, epochs=10_000)

for sample in inputs:
    print(sample, "->", network.predict(sample))
```

## Project structure

```text
NeuroForge/
├── neuroforge/
│   ├── __init__.py
│   ├── activations.py
│   ├── datasets.py
│   ├── demo.py
│   ├── network.py
│   ├── multiclass.py
│   ├── regression.py
│   ├── vision.py
│   ├── library.py
│   └── server.py
├── tests/
│   ├── test_network.py
│   ├── test_datasets.py
│   ├── test_multiclass.py
│   ├── test_regression.py
│   ├── test_vision.py
│   ├── test_library.py
│   └── test_server.py
├── web/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── .github/workflows/tests.yml
├── pyproject.toml
├── .gitignore
└── README.md
```

## Learning note

A neural network learns by adjusting numerical parameters called **weights** and **biases** so its predictions become closer to expected answers. NeuroForge exposes those calculations and visualizes the network so you can experiment with them.

## Roadmap

- [x] Implement a neural-network engine from scratch.
- [x] Train a network to solve XOR.
- [x] Build a browser-based visualization laboratory.
- [x] Add built-in logic datasets and training metrics.
- [x] Support deeper network architectures.
- [x] Import custom CSV classification datasets.
- [x] Export, load, and run inference with trained model files.
- [x] Add SGD, Momentum, and Adam optimizers.
- [x] Add mean squared error and binary cross-entropy losses.
- [x] Add layer-by-layer forward propagation inspection.
- [x] Add a one-step backpropagation and weight-update playground.
- [x] Visualize model decision boundaries for two-input binary classifiers.
- [x] Add mini-batch training and L2 regularization.
- [x] Add deterministic train/validation/test splitting for datasets with enough rows.
- [x] Add held-out validation and test metrics.
- [x] Add synthetic concentric-circle and diagonal datasets.
- [x] Add optimizer comparison experiments.
- [x] Add bounded optimizer and learning-rate sweeps.
- [x] Add a persistent local dataset and model library.
- [x] Add a three-class softmax classifier with held-out evaluation and inference.
- [x] Add continuous-value regression and regression metrics.
- [x] Add residual MLP skip connections and residual CNN image classification.
- [x] Add optional GPU-accelerated CNN training with CPU fallback.
- [x] Automatically persist experiment configurations, metrics, and learning curves.
- [x] Save and reload binary, regression, and multi-class datasets.

## License

MIT — see [LICENSE](LICENSE).
