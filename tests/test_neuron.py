"""Tests for ArtificialNeuron and the learning functions."""

import math
import unittest

from artificial_neuron import ArtificialNeuron, evaluate, train

OR_SAMPLES = [([0, 0], 0.0), ([0, 1], 1.0), ([1, 0], 1.0), ([1, 1], 1.0)]


def parameters(neuron: ArtificialNeuron) -> tuple:
    return neuron.weights, neuron.memory_weights, neuron.bias


class InitializationTests(unittest.TestCase):
    def test_defaults(self) -> None:
        neuron = ArtificialNeuron(3)
        self.assertEqual(neuron.input_size, 3)
        self.assertEqual(parameters(neuron), ((0.0,) * 3, (0.0,) * 3, 0.0))
        self.assertEqual(neuron.memory.state, (0.0,) * 3)

    def test_rejects_invalid_arguments(self) -> None:
        for kwargs in (
            {"input_size": 0},
            {"input_size": 1, "learning_rate": 0},
            {"input_size": 1, "activation": "unknown"},
            {"input_size": 2, "weights": [1.0]},
            {"input_size": 1, "bias": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ArtificialNeuron(**kwargs)


class ProcessingTests(unittest.TestCase):
    def test_weighted_sum_and_activation(self) -> None:
        neuron = ArtificialNeuron(2, weights=[2.0, -1.0], bias=0.5)
        self.assertAlmostEqual(neuron.forward([1.0, 3.0]), 1 / (1 + math.exp(0.5)))

    def test_other_activations(self) -> None:
        for name, expected in (("linear", 2.0), ("tanh", math.tanh(2.0))):
            neuron = ArtificialNeuron(1, weights=[2.0], activation=name)
            self.assertAlmostEqual(neuron.predict([1.0]), expected)

    def test_extreme_sum_does_not_overflow(self) -> None:
        neuron = ArtificialNeuron(1, weights=[1000.0])
        self.assertEqual(neuron.predict([-10.0]), 0.0)
        self.assertEqual(neuron.predict([10.0]), 1.0)

    def test_wrong_input_length(self) -> None:
        with self.assertRaises(ValueError):
            ArtificialNeuron(2).forward([1.0])


class MemoryBehaviorTests(unittest.TestCase):
    def make(self) -> ArtificialNeuron:
        return ArtificialNeuron(
            1, alpha=0.5, weights=[1.0], memory_weights=[2.0], activation="linear"
        )

    def test_past_input_changes_later_output(self) -> None:
        neuron = self.make()
        self.assertEqual(neuron.forward([1.0]), 1.0)  # nothing remembered yet
        self.assertEqual(neuron.forward([0.0]), 1.0)  # 2 * 0.5
        self.assertEqual(neuron.forward([0.0]), 0.5)  # 2 * 0.25

    def test_predict_does_not_change_memory(self) -> None:
        neuron = self.make()
        neuron.forward([1.0])
        before = neuron.memory.state
        neuron.predict([10.0])
        self.assertEqual(neuron.memory.state, before)

    def test_reset_memory_keeps_learning(self) -> None:
        neuron = self.make()
        neuron.train_step([1.0], 3.0)
        learned = parameters(neuron)
        neuron.reset()
        self.assertEqual(neuron.memory.state, (0.0,))
        self.assertEqual(parameters(neuron), learned)

    def test_reset_parameters(self) -> None:
        neuron = self.make()
        initial = parameters(neuron)
        neuron.train_step([1.0], 3.0)
        neuron.reset(parameters=True)
        self.assertEqual(parameters(neuron), initial)
        self.assertEqual(neuron.memory.state, (0.0,))


class LearningTests(unittest.TestCase):
    def test_weight_adjustment_matches_delta_rule(self) -> None:
        neuron = ArtificialNeuron(1, activation="linear", learning_rate=0.1)
        neuron.memory.update([1.0])  # memory = 0.5
        error = neuron.train_step([2.0], 1.0)
        self.assertEqual(error, 1.0)
        self.assertAlmostEqual(neuron.weights[0], 0.2)
        self.assertAlmostEqual(neuron.memory_weights[0], 0.05)
        self.assertAlmostEqual(neuron.bias, 0.1)
        self.assertEqual(neuron.memory.state, (1.25,))

    def test_analytic_gradient_matches_numeric_gradient(self) -> None:
        for activation in ("sigmoid", "tanh", "linear"):
            with self.subTest(activation=activation):

                def loss(weight: float) -> float:
                    n = ArtificialNeuron(1, weights=[weight], activation=activation)
                    return 0.5 * (n.predict([0.7]) - 0.2) ** 2

                neuron = ArtificialNeuron(
                    1, weights=[0.3], activation=activation, learning_rate=1.0
                )
                neuron.train_step([0.7], 0.2)
                numeric = (loss(0.3 + 1e-6) - loss(0.3 - 1e-6)) / 2e-6
                self.assertAlmostEqual(0.3 - neuron.weights[0], numeric, places=6)

    def test_repeated_training_improves(self) -> None:
        neuron = ArtificialNeuron(2, learning_rate=1.0)
        history = train(neuron, OR_SAMPLES, epochs=500)
        self.assertEqual(len(history), 501)
        self.assertAlmostEqual(history[0], 0.25)
        self.assertLess(history[10], history[0])
        self.assertLess(history[-1], 0.01)
        for inputs, target in OR_SAMPLES:
            neuron.reset()
            self.assertEqual(round(neuron.forward(inputs)), target)

    def test_learns_task_that_requires_memory(self) -> None:
        bits = [1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0]
        samples = [([b], float(p)) for p, b in zip([0, *bits], bits)]
        neuron = ArtificialNeuron(1, alpha=0.1, learning_rate=1.0)
        train(neuron, samples, epochs=300, reset_each_sample=False)
        with_memory = evaluate(neuron, samples, reset_each_sample=False)
        without_memory = evaluate(neuron, samples, reset_each_sample=True)
        self.assertLess(with_memory, 0.02)
        self.assertGreater(without_memory, 0.2)

    def test_evaluate_has_no_side_effects(self) -> None:
        neuron = ArtificialNeuron(2, seed=1)
        neuron.forward([1.0, 1.0])
        before = parameters(neuron), neuron.memory.state
        evaluate(neuron, OR_SAMPLES)
        self.assertEqual((parameters(neuron), neuron.memory.state), before)

    def test_divergence_leaves_neuron_unchanged(self) -> None:
        neuron = ArtificialNeuron(1, activation="linear", learning_rate=1e308)
        with self.assertRaises(OverflowError):
            neuron.train_step([10.0], 10.0)
        self.assertEqual(parameters(neuron), ((0.0,), (0.0,), 0.0))
        self.assertEqual(neuron.memory.state, (0.0,))

    def test_invalid_training_arguments(self) -> None:
        with self.assertRaises(ValueError):
            train(ArtificialNeuron(2), [], epochs=1)
        with self.assertRaises(ValueError):
            train(ArtificialNeuron(2), OR_SAMPLES, epochs=-1)


class DeterminismTests(unittest.TestCase):
    def run_once(self, seed: int) -> tuple:
        neuron = ArtificialNeuron(2, seed=seed)
        history = train(neuron, OR_SAMPLES, epochs=20)
        outputs = [neuron.forward(inputs) for inputs, _ in OR_SAMPLES]
        return history, outputs, parameters(neuron), neuron.memory.state

    def test_same_parameters_give_identical_results(self) -> None:
        self.assertEqual(self.run_once(42), self.run_once(42))

    def test_seed_changes_initial_weights(self) -> None:
        self.assertNotEqual(
            ArtificialNeuron(2, seed=1).weights, ArtificialNeuron(2, seed=2).weights
        )


if __name__ == "__main__":
    unittest.main()
