"""Host tests for the Android bridge (no Android needed)."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "android/app/src/main/python"))

from neuron_bridge import Session  # noqa: E402

from artificial_neuron import ArtificialNeuron, train  # noqa: E402

OR = "0,0 -> 0\n0,1 -> 1\n1,0 -> 1\n1,1 -> 1\n"


class BridgeTests(unittest.TestCase):
    def test_process_updates_memory_output_and_history(self) -> None:
        state = json.loads(Session().process("1, 0"))
        self.assertEqual(state["memory"], [0.5, 0.0])
        self.assertEqual(state["output"], 0.5)
        self.assertEqual(len(state["history"]), 1)

    def test_training_matches_the_engine(self) -> None:
        state = json.loads(Session().train(OR, "500", False))
        neuron = ArtificialNeuron(2, learning_rate=1.0)
        history = train(neuron, [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 1)], 500)
        self.assertEqual(state["weights"], list(neuron.weights))
        self.assertEqual(state["bias"], neuron.bias)
        self.assertEqual(state["training"]["after"], history[-1])
        self.assertEqual(state["training"]["curve"][-1], history[-1])
        self.assertEqual(len(state["training"]["predictions"]), 4)

    def test_resets(self) -> None:
        session = Session()
        session.train(OR, "20", False)
        session.process("1 1")
        after_memory = json.loads(session.reset_memory())
        self.assertEqual(after_memory["memory"], [0.0, 0.0])
        self.assertNotEqual(after_memory["weights"], [0.0, 0.0])
        after_all = json.loads(session.reset_all())
        self.assertEqual(after_all["weights"], [0.0, 0.0])
        self.assertEqual(after_all["history"], [])
        self.assertIsNone(after_all["training"])

    def test_configure(self) -> None:
        state = json.loads(Session().configure("3", "0.8", "0.2"))
        self.assertEqual((state["inputSize"], state["alpha"], state["learningRate"]), (3, 0.8, 0.2))

    def test_bad_input_is_rejected_without_changing_state(self) -> None:
        session = Session()
        before = session.state()
        bad_calls = [
            lambda: session.process("hola"),
            lambda: session.process("1"),
            lambda: session.process("nan 0"),
            lambda: session.process(""),
            lambda: session.train("0,0 0", "10", False),
            lambda: session.train("0,0 -> 2", "10", False),
            lambda: session.train(OR, "0", False),
            lambda: session.configure("9", "0.5", "1"),
            lambda: session.configure("2", "1", "1"),
        ]
        for call in bad_calls:
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(session.state(), before)


if __name__ == "__main__":
    unittest.main()
