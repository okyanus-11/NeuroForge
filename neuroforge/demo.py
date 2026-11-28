"""Train a tiny neural network to learn XOR."""

from .datasets import XOR_INPUTS, XOR_TARGETS
from .network import NeuralNetwork


def main() -> None:
    network = NeuralNetwork(
        layer_sizes=[2, 4, 1],
        activations=["sigmoid", "sigmoid"],
        learning_rate=0.8,
        seed=7,
    )

    print("NeuroForge — XOR learning demo")
    print("Training a [2, 4, 1] network...\n")
    history = network.train(XOR_INPUTS, XOR_TARGETS, epochs=10_000)

    print(f"Initial loss: {history[0]:.6f}")
    print(f"Final loss:   {history[-1]:.6f}\n")
    print("Predictions:")
    for sample, expected in zip(XOR_INPUTS, XOR_TARGETS):
        prediction = network.predict(sample)[0]
        print(f"  {sample} -> {prediction:.4f} (expected {expected[0]:.0f})")


if __name__ == "__main__":
    main()
