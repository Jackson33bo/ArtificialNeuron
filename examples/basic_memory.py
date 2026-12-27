"""Demonstrate recurrent memory and learning with a single neuron."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from a fresh clone without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from artificial_neuron import ArtificialNeuron, evaluate, train  # noqa: E402


def show_memory() -> None:
    """Feed a sequence to an untrained neuron with hand-set weights."""
    print("1. Sequential inputs (fixed weights, alpha=0.7)")
    neuron = ArtificialNeuron(1, alpha=0.7, weights=[1.0], memory_weights=[3.0], bias=-2.0)
    print("   step  input  memory before  output  memory after")
    for step, value in enumerate([1.0, 1.0, 0.0, 0.0, 0.0, 1.0], start=1):
        before = neuron.memory.state[0]
        output = neuron.forward([value])
        after = neuron.memory.state[0]
        print(f"   {step:>4}  {value:>5.1f}  {before:>13.3f}  {output:>6.3f}  {after:>12.3f}")
    neuron.reset()
    print(f"   After reset: memory={neuron.memory.state[0]:.3f}\n")


def learn_association() -> None:
    """Learn the logical OR of two inputs."""
    print("2. Learning an association (logical OR)")
    samples = [([0, 0], 0.0), ([0, 1], 1.0), ([1, 0], 1.0), ([1, 1], 1.0)]
    neuron = ArtificialNeuron(2, learning_rate=1.0)
    history = train(neuron, samples, epochs=500)
    for epoch in (0, 1, 10, 100, 500):
        print(f"   epoch {epoch:>3}: mean squared error = {history[epoch]:.4f}")
    for inputs, target in samples:
        neuron.reset()
        print(f"   {inputs} -> {neuron.forward(inputs):.3f} (target {target:.0f})")
    print()


def learn_from_the_past() -> None:
    """Learn to output the previous input, which requires memory."""
    print("3. A task that needs memory: output the PREVIOUS input")
    bits = [1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0]
    samples = [([bit], float(previous)) for previous, bit in zip([0, *bits], bits)]
    neuron = ArtificialNeuron(1, alpha=0.1, learning_rate=1.0)
    history = train(neuron, samples, epochs=300, reset_each_sample=False)
    print(f"   error before training:        {history[0]:.4f}")
    print(f"   error after training:         {history[-1]:.4f}")
    print(f"   same neuron, memory cleared:  {evaluate(neuron, samples):.4f}")
    neuron.reset()
    test_bits = [0, 1, 0, 0, 1, 1, 0, 1]
    predicted = [round(neuron.forward([bit])) for bit in test_bits]
    print(f"   unseen input:    {test_bits}")
    print(f"   expected output: {[0, *test_bits[:-1]]}")
    print(f"   neuron output:   {predicted}")


if __name__ == "__main__":
    show_memory()
    learn_association()
    learn_from_the_past()
