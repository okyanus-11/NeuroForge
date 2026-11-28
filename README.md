# NeuroForge

**An interactive, from-scratch neural network laboratory.**

NeuroForge is a learning-focused project for building, training, and visualizing artificial neural networks. The goal is to make the inner workings of machine learning understandable—not hide them behind a framework.

## Current status

🚧 Early development — Milestone 1: a working neural-network engine.

### What works now
- Fully connected feed-forward neural networks.
- Configurable layer sizes and activation functions.
- Forward propagation and backpropagation.
- Mean squared error loss and stochastic gradient descent.
- Reproducible weight initialization.
- A runnable XOR learning demo.
- Automated tests using Python's standard library.

### Roadmap
- [x] Build a neural-network engine from scratch.
- [x] Train a network to solve XOR.
- [ ] Add more datasets and training metrics.
- [ ] Add model save/load support.
- [ ] Build an interactive visualization interface.
- [ ] Add a dataset playground.
- [ ] Add more optimizers and network types.

## Quick start

Requires Python 3.10 or newer. The core engine has **no third-party dependencies**.

```bash
git clone https://github.com/okyanus-11/NeuroForge.git
cd NeuroForge
python -m neuroforge.demo
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Use the engine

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
neuroforge/
├── neuroforge/
│   ├── __init__.py
│   ├── activations.py
│   ├── datasets.py
│   ├── demo.py
│   └── network.py
├── tests/
│   └── test_network.py
├── .gitignore
├── LICENSE
└── README.md
```

## Learning note

A neural network does not understand examples the way a person does. It adjusts numerical parameters called **weights** and **biases** so that its predictions become closer to the expected answers. NeuroForge exposes those calculations so they can be explored.

## License

MIT — see [LICENSE](LICENSE).
