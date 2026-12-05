import tempfile
import unittest
from pathlib import Path

from neuroforge import NeuralNetwork
from neuroforge.datasets import XOR_INPUTS, XOR_TARGETS, validate_binary_dataset


class NeuralNetworkTests(unittest.TestCase):
    def test_predict_has_expected_output_size(self):
        network = NeuralNetwork([2, 3, 1], seed=1)
        self.assertEqual(len(network.predict([0.0, 1.0])), 1)

    def test_training_reduces_xor_loss(self):
        network = NeuralNetwork(
            [2, 4, 1],
            activations=["sigmoid", "sigmoid"],
            learning_rate=0.8,
            seed=7,
        )
        history = network.train(XOR_INPUTS, XOR_TARGETS, epochs=10_000)
        self.assertLess(history[-1], history[0] * 0.1)
        predictions = [network.predict(sample)[0] for sample in XOR_INPUTS]
        for prediction, target in zip(predictions, [0.0, 1.0, 1.0, 0.0]):
            self.assertEqual(prediction >= 0.5, target == 1.0)

    def test_network_supports_multiple_hidden_layers(self):
        network = NeuralNetwork(
            [2, 5, 3, 1],
            activations=["tanh", "relu", "sigmoid"],
            seed=9,
        )
        self.assertEqual(len(network.predict([0.0, 1.0])), 1)
        self.assertEqual(network.layer_sizes, [2, 5, 3, 1])

    def test_forward_trace_exposes_weighted_sums_and_activations(self):
        network = NeuralNetwork([2, 2, 1], seed=3)
        trace = network.forward_trace([0.25, 0.75])

        self.assertEqual([layer["kind"] for layer in trace], ["input", "hidden", "output"])
        self.assertEqual(trace[0]["values"], [0.25, 0.75])
        self.assertEqual(len(trace[1]["weighted_sums"]), 2)
        self.assertEqual(len(trace[1]["values"]), 2)
        self.assertEqual(len(trace[2]["weighted_sums"]), 1)
        self.assertEqual(trace[2]["activation"], "sigmoid")

    def test_backpropagation_step_changes_weights_and_reports_error_signals(self):
        network = NeuralNetwork([2, 2, 1], learning_rate=0.5, seed=5)
        before = [[row[:] for row in layer] for layer in network.weights]
        trace = network.learn_step_trace([0.0, 1.0], [1.0])
        self.assertEqual(len(trace["layers"]), 2)
        self.assertEqual(len(trace["layers"][-1]["neurons"]), 1)
        self.assertNotEqual(network.weights, before)
        self.assertIn("weights_before", trace["layers"][0]["neurons"][0])
        self.assertIn("weights_after", trace["layers"][0]["neurons"][0])


    def test_adam_optimizer_trains_xor(self):
        network = NeuralNetwork([2, 6, 1], learning_rate=0.03, seed=7, optimizer="adam")
        history = network.train(XOR_INPUTS, XOR_TARGETS, epochs=6000)
        self.assertLess(history[-1], 0.05)
        for sample, target in zip(XOR_INPUTS, XOR_TARGETS):
            self.assertEqual(network.predict(sample)[0] >= 0.5, target[0] == 1.0)

    def test_momentum_optimizer_updates_parameters(self):
        network = NeuralNetwork([2, 3, 1], seed=3, optimizer="momentum")
        before = [[row[:] for row in layer] for layer in network.weights]
        network.train(XOR_INPUTS, XOR_TARGETS, epochs=5)
        self.assertNotEqual(before, network.weights)

    def test_binary_cross_entropy_reduces_loss(self):
        network = NeuralNetwork([2, 5, 1], learning_rate=0.03, seed=7,
                                optimizer="adam", loss="binary_cross_entropy")
        history = network.train(XOR_INPUTS, XOR_TARGETS, epochs=6000)
        self.assertLess(history[-1], 0.1)

    def test_model_round_trip_preserves_optimizer_and_loss(self):
        network = NeuralNetwork([2, 3, 1], seed=2, optimizer="adam",
                                loss="binary_cross_entropy")
        restored = NeuralNetwork.from_dict(network.to_dict())
        self.assertEqual(restored.optimizer, "adam")
        self.assertEqual(restored.loss_name, "binary_cross_entropy")


    def test_optimizer_aware_learning_step_reports_optimizer(self):
        network = NeuralNetwork([2, 3, 1], learning_rate=0.03, seed=4, optimizer="adam")
        trace = network.learn_step_trace([0.0, 1.0], [1.0])
        self.assertEqual(trace["optimizer"], "adam")
        self.assertNotEqual(trace["layers"][0]["neurons"][0]["weights_before"],
                            trace["layers"][0]["neurons"][0]["weights_after"])

    def test_binary_cross_entropy_requires_sigmoid_output(self):
        network = NeuralNetwork([2, 2, 1], activations=["tanh", "linear"],
                                loss="binary_cross_entropy")
        with self.assertRaises(ValueError):
            network.train_sample([0.0, 1.0], [1.0])

    def test_minibatch_training_and_l2_configuration(self):
        network = NeuralNetwork([2, 5, 1], learning_rate=0.03, seed=7,
                                optimizer="adam", l2=0.01)
        history = network.train(XOR_INPUTS, XOR_TARGETS, epochs=200, batch_size=2)
        self.assertEqual(len(history), 200)
        self.assertEqual(network.to_dict()["l2"], 0.01)
        restored = NeuralNetwork.from_dict(network.to_dict())
        self.assertEqual(restored.l2, 0.01)

    def test_invalid_batch_size_is_rejected(self):
        network = NeuralNetwork([2, 2, 1], seed=1)
        with self.assertRaises(ValueError):
            network.train(XOR_INPUTS, XOR_TARGETS, epochs=2, batch_size=5)

    def test_unknown_optimizer_and_loss_are_rejected(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 1], optimizer="magic")
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 1], loss="mystery")

    def test_rejects_non_finite_learning_rate(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 1], learning_rate=float("nan"))

    def test_rejects_wrong_input_size(self):
        network = NeuralNetwork([2, 1], seed=1)
        with self.assertRaises(ValueError):
            network.predict([1.0])

    def test_rejects_wrong_target_size(self):
        network = NeuralNetwork([2, 1], seed=1)
        with self.assertRaises(ValueError):
            network.train_sample([0.0, 1.0], [0.0, 1.0])

    def test_model_round_trip_preserves_predictions(self):
        network = NeuralNetwork([2, 4, 1], seed=7)
        network.train(XOR_INPUTS, XOR_TARGETS, epochs=500)
        restored = NeuralNetwork.from_dict(network.to_dict())
        for sample in XOR_INPUTS:
            self.assertEqual(network.predict(sample), restored.predict(sample))

    def test_model_can_be_saved_and_loaded(self):
        network = NeuralNetwork([2, 3, 1], seed=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.nf"
            network.save(path)
            restored = NeuralNetwork.load(path)
        self.assertEqual(network.to_dict(), restored.to_dict())

    def test_model_rejects_wrong_weight_shape(self):
        data = NeuralNetwork([2, 2, 1], seed=1).to_dict()
        data["weights"][0][0].pop()
        with self.assertRaises(ValueError):
            NeuralNetwork.from_dict(data)

    def test_model_rejects_non_finite_parameters(self):
        data = NeuralNetwork([2, 1], seed=1).to_dict()
        data["weights"][0][0][0] = float("nan")
        with self.assertRaises(ValueError):
            NeuralNetwork.from_dict(data)

    def test_custom_dataset_validation_accepts_binary_rows(self):
        inputs, targets = validate_binary_dataset(
            [[0, 0], [0, 1]],
            [[0], [1]],
        )
        self.assertEqual(inputs, [[0.0, 0.0], [0.0, 1.0]])
        self.assertEqual(targets, [[0.0], [1.0]])

    def test_custom_dataset_rejects_non_binary_targets(self):
        with self.assertRaises(ValueError):
            validate_binary_dataset([[0, 0], [1, 1]], [[0], [0.5]])

    def test_custom_dataset_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            validate_binary_dataset([[0, float("inf")], [1, 1]], [[0], [1]])

    def test_invalid_architecture_is_rejected(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2], seed=1)



    def test_residual_mlp_trains_and_round_trips(self):
        network = NeuralNetwork([2, 5, 5, 1], activations=["tanh", "tanh", "sigmoid"],
                                learning_rate=0.03, optimizer="adam", residual=True, seed=13)
        history = network.train(XOR_INPUTS, XOR_TARGETS, epochs=100)
        self.assertTrue(all(value >= 0 for value in history))
        self.assertTrue(network.forward_trace([0.2, 0.8])[2]["skip_connection"])
        restored = NeuralNetwork.from_dict(network.to_dict())
        self.assertTrue(restored.residual)
        self.assertEqual(network.predict([0.2, 0.8]), restored.predict([0.2, 0.8]))

    def test_residual_mode_requires_boolean(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 2, 1], residual="yes")

if __name__ == "__main__":
    unittest.main()

    def test_single_sample_training_backpropagates_residual_skip_gradient(self):
        trained = NeuralNetwork(
            [2, 2, 2, 1],
            activations=["tanh", "tanh", "sigmoid"],
            learning_rate=0.1,
            seed=17,
            residual=True,
        )
        reference = NeuralNetwork(
            [2, 2, 2, 1],
            activations=["tanh", "tanh", "sigmoid"],
            learning_rate=0.1,
            seed=17,
            residual=True,
        )

        _, gradients_w, gradients_b = reference._sample_gradients(
            [0.25, 0.75], [1.0]
        )
        reference._apply_gradients(gradients_w, gradients_b)
        trained.train_sample([0.25, 0.75], [1.0])

        self.assertEqual(trained.weights, reference.weights)
        self.assertEqual(trained.biases, reference.biases)
