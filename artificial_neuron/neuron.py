"""A single artificial neuron with recurrent memory."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

from .learning import delta_rule
from .memory import RecurrentMemory, to_vector


def _sigmoid(z: float) -> float:
    # Two branches so that math.exp never overflows.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


# name -> (function, derivative written in terms of the function's output)
ACTIVATIONS: dict[str, tuple[Callable[[float], float], Callable[[float], float]]] = {
    "sigmoid": (_sigmoid, lambda y: y * (1.0 - y)),
    "tanh": (math.tanh, lambda y: 1.0 - y * y),
    "linear": (lambda z: z, lambda y: 1.0),
}


class ArtificialNeuron:
    """Neuron whose output depends on the current input and on past inputs.

    For input ``x`` and the memory ``m`` of *earlier* inputs::

        y = activation(w . x + u . m + bias)
        m = alpha * m + (1 - alpha) * x

    ``w`` are the input weights and ``u`` the memory (recurrent) weights.
    The output is computed before the memory is updated, so ``w`` only sees
    the present and ``u`` only sees the past.
    """

    def __init__(
        self,
        input_size: int,
        *,
        alpha: float = 0.5,
        learning_rate: float = 0.5,
        activation: str = "sigmoid",
        weights: Sequence[float] | None = None,
        memory_weights: Sequence[float] | None = None,
        bias: float = 0.0,
        seed: int | None = None,
    ) -> None:
        """Create a neuron.

        Args:
            input_size: Number of inputs.
            alpha: Memory retention factor, ``0 <= alpha < 1``.
            learning_rate: Step size for learning, greater than 0.
            activation: ``"sigmoid"``, ``"tanh"`` or ``"linear"``.
            weights: Initial input weights.
            memory_weights: Initial memory weights.
            bias: Initial bias.
            seed: If given, weights not passed explicitly are drawn uniformly
                from [-0.5, 0.5] with this seed; otherwise they are zero.

        Raises:
            ValueError: If an argument is invalid.
        """
        self.memory = RecurrentMemory(input_size, alpha)
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        self.activation = activation
        self.learning_rate = learning_rate

        rng = random.Random(seed) if seed is not None else None

        def initial(given: Sequence[float] | None, name: str) -> list[float]:
            if given is not None:
                return to_vector(given, input_size, name)
            if rng is None:
                return [0.0] * input_size
            return [rng.uniform(-0.5, 0.5) for _ in range(input_size)]

        self._weights = initial(weights, "weights")
        self._memory_weights = initial(memory_weights, "memory_weights")
        (self._bias,) = to_vector([bias], 1, "bias")
        self._initial = (tuple(self._weights), tuple(self._memory_weights), self._bias)

    @property
    def input_size(self) -> int:
        """Number of inputs."""
        return self.memory.size

    @property
    def learning_rate(self) -> float:
        """Step size used by :meth:`train_step`."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not (math.isfinite(value) and value > 0):
            raise ValueError("learning_rate must be a finite number greater than 0")
        self._learning_rate = float(value)

    @property
    def weights(self) -> tuple[float, ...]:
        """Weights applied to the current input."""
        return tuple(self._weights)

    @property
    def memory_weights(self) -> tuple[float, ...]:
        """Weights applied to the memory of past inputs."""
        return tuple(self._memory_weights)

    @property
    def bias(self) -> float:
        """Constant offset added to the weighted sum."""
        return self._bias

    def predict(self, inputs: Sequence[float]) -> float:
        """Return the output for ``inputs`` without changing the neuron."""
        return self._output(to_vector(inputs, self.input_size, "inputs"))

    def forward(self, inputs: Sequence[float]) -> float:
        """Return the output for ``inputs``, then store them in memory."""
        output = self.predict(inputs)
        self.memory.update(inputs)
        return output

    def train_step(self, inputs: Sequence[float], target: float) -> float:
        """Learn from one example, then store the input in memory.

        Performs one gradient step on ``0.5 * (y - target) ** 2``.

        Returns:
            The error ``target - y`` measured *before* the weights changed.

        Raises:
            ValueError: If the inputs or target are invalid.
            OverflowError: If learning diverged; the neuron is left unchanged.
        """
        x = to_vector(inputs, self.input_size, "inputs")
        (goal,) = to_vector([target], 1, "target")
        output = self._output(x)
        delta = (output - goal) * ACTIVATIONS[self.activation][1](output)
        past = self.memory.state
        rate = self.learning_rate

        weights = delta_rule(self._weights, x, delta, rate)
        memory_weights = delta_rule(self._memory_weights, past, delta, rate)
        (bias,) = delta_rule([self._bias], [1.0], delta, rate)
        if not all(map(math.isfinite, [*weights, *memory_weights, bias])):
            raise OverflowError("learning diverged; use a smaller learning_rate")

        self._weights, self._memory_weights, self._bias = weights, memory_weights, bias
        self.memory.update(x)
        return goal - output

    def reset(self, *, parameters: bool = False) -> None:
        """Clear the memory; with ``parameters=True`` also undo all learning."""
        self.memory.reset()
        if parameters:
            weights, memory_weights, self._bias = self._initial
            self._weights = list(weights)
            self._memory_weights = list(memory_weights)

    def _output(self, x: list[float]) -> float:
        z = self._bias
        z += sum(w * v for w, v in zip(self._weights, x))
        z += sum(u * m for u, m in zip(self._memory_weights, self.memory.state))
        return ACTIVATIONS[self.activation][0](z)
