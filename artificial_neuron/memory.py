"""Recurrent in-RAM memory for an artificial neuron."""

from __future__ import annotations

import math
from collections.abc import Sequence


def to_vector(values: Sequence[float], size: int, name: str) -> list[float]:
    """Return ``values`` as a list of ``size`` finite floats.

    Raises:
        ValueError: If the length is wrong or a value is NaN or infinite.
    """
    vector = [float(value) for value in values]
    if len(vector) != size:
        raise ValueError(f"{name} must have {size} values, got {len(vector)}")
    if not all(math.isfinite(value) for value in vector):
        raise ValueError(f"{name} must contain only finite numbers")
    return vector


class RecurrentMemory:
    """Exponential moving average of past input vectors.

    After each input ``x`` the state ``m`` becomes::

        m = alpha * m + (1 - alpha) * x

    ``alpha`` close to 1 forgets slowly; ``alpha = 0`` keeps only the last
    input. The state lives only in this object; nothing is written to disk.
    """

    def __init__(self, size: int, alpha: float = 0.5) -> None:
        """Create a zeroed memory of ``size`` channels.

        Args:
            size: Number of channels, one per neuron input.
            alpha: Retention factor, with ``0 <= alpha < 1``.

        Raises:
            ValueError: If ``size`` or ``alpha`` is out of range.
        """
        if size < 1:
            raise ValueError("size must be at least 1")
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must satisfy 0 <= alpha < 1")
        self._size = size
        self._alpha = float(alpha)
        self._state = [0.0] * size

    @property
    def size(self) -> int:
        """Number of channels."""
        return self._size

    @property
    def alpha(self) -> float:
        """Retention factor."""
        return self._alpha

    @property
    def state(self) -> tuple[float, ...]:
        """Read-only snapshot of the current state."""
        return tuple(self._state)

    def update(self, inputs: Sequence[float]) -> tuple[float, ...]:
        """Blend ``inputs`` into the state and return the new state."""
        values = to_vector(inputs, self._size, "inputs")
        self._state = [
            self._alpha * previous + (1.0 - self._alpha) * current
            for previous, current in zip(self._state, values)
        ]
        return self.state

    def restore(self, state: Sequence[float]) -> None:
        """Replace the state with a previously taken snapshot."""
        self._state = to_vector(state, self._size, "state")

    def reset(self) -> None:
        """Forget everything (set the state to zero)."""
        self._state = [0.0] * self._size
