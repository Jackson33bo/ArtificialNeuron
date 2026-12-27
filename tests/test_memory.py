"""Tests for RecurrentMemory."""

import unittest

from artificial_neuron import RecurrentMemory


class MemoryTests(unittest.TestCase):
    def test_starts_empty(self) -> None:
        self.assertEqual(RecurrentMemory(3).state, (0.0, 0.0, 0.0))

    def test_update_follows_formula(self) -> None:
        memory = RecurrentMemory(2, alpha=0.8)
        first = memory.update([1.0, -2.0])
        self.assertAlmostEqual(first[0], 0.2)
        self.assertAlmostEqual(first[1], -0.4)
        second = memory.update([0.5, 0.0])
        self.assertAlmostEqual(second[0], 0.8 * 0.2 + 0.2 * 0.5)
        self.assertAlmostEqual(second[1], 0.8 * -0.4)

    def test_retains_and_gradually_forgets(self) -> None:
        memory = RecurrentMemory(1, alpha=0.5)
        memory.update([1.0])
        for expected in (0.25, 0.125, 0.0625):
            self.assertAlmostEqual(memory.update([0.0])[0], expected)

    def test_alpha_zero_keeps_only_last_input(self) -> None:
        memory = RecurrentMemory(1, alpha=0.0)
        memory.update([5.0])
        self.assertEqual(memory.update([2.0]), (2.0,))

    def test_reset(self) -> None:
        memory = RecurrentMemory(2)
        memory.update([1.0, 1.0])
        memory.reset()
        self.assertEqual(memory.state, (0.0, 0.0))

    def test_rejects_invalid_values(self) -> None:
        for alpha in (-0.1, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                RecurrentMemory(1, alpha=alpha)
        with self.assertRaises(ValueError):
            RecurrentMemory(0)
        memory = RecurrentMemory(2)
        for bad in ([1.0], [1.0, float("nan")], [float("inf"), 0.0]):
            with self.assertRaises(ValueError):
                memory.update(bad)
        self.assertEqual(memory.state, (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
