"""Delta-rule learning, error measurement and training loops."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .neuron import ArtificialNeuron

Sample = tuple[Sequence[float], float]


def squared_error(prediction: float, target: float) -> float:
    """Return ``(prediction - target) ** 2``."""
    return (prediction - target) ** 2


def delta_rule(
    weights: Sequence[float],
    features: Sequence[float],
    delta: float,
    learning_rate: float,
) -> list[float]:
    """Return ``weights`` moved one gradient step: ``w - lr * delta * feature``.

    ``delta`` is the derivative of the loss with respect to the weighted sum.
    """
    return [w - learning_rate * delta * f for w, f in zip(weights, features, strict=True)]


def evaluate(
    neuron: ArtificialNeuron,
    samples: Sequence[Sample],
    *,
    reset_each_sample: bool = True,
) -> float:
    """Return the mean squared error over ``samples`` without changing the neuron.

    Args:
        neuron: Neuron to measure.
        samples: ``(inputs, target)`` pairs.
        reset_each_sample: If True, every sample starts from empty memory
            (independent associations). If False, the samples form one
            sequence that starts from empty memory.

    Raises:
        ValueError: If ``samples`` is empty.
    """
    if not samples:
        raise ValueError("samples must not be empty")
    saved = neuron.memory.state
    try:
        neuron.memory.reset()
        total = 0.0
        for inputs, target in samples:
            if reset_each_sample:
                neuron.memory.reset()
            total += squared_error(neuron.forward(inputs), target)
        return total / len(samples)
    finally:
        neuron.memory.restore(saved)


def train(
    neuron: ArtificialNeuron,
    samples: Iterable[Sample],
    epochs: int,
    *,
    reset_each_sample: bool = True,
) -> list[float]:
    """Train ``neuron`` online and return the error history.

    ``history[0]`` is the error before training and ``history[i]`` the error
    after epoch ``i``, so the list has ``epochs + 1`` entries. Memory is empty
    when this function returns. See :func:`evaluate` for ``reset_each_sample``.

    Raises:
        ValueError: If ``epochs`` is negative or ``samples`` is empty.
    """
    if epochs < 0:
        raise ValueError("epochs must not be negative")
    data = list(samples)
    history = [evaluate(neuron, data, reset_each_sample=reset_each_sample)]
    for _ in range(epochs):
        neuron.memory.reset()
        for inputs, target in data:
            if reset_each_sample:
                neuron.memory.reset()
            neuron.train_step(inputs, target)
        history.append(evaluate(neuron, data, reset_each_sample=reset_each_sample))
    neuron.memory.reset()
    return history
