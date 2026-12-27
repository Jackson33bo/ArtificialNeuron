"""Bridge between the Android UI and the unchanged ``artificial_neuron`` engine.

Only text parsing, temporary history and JSON serialization live here. All
neuron behavior comes from the engine. Nothing is written to disk.
"""

from __future__ import annotations

import json
from collections import deque

from artificial_neuron import ArtificialNeuron, train

MAX_INPUTS = 8
MAX_EPOCHS = 5000
MAX_SAMPLES = 100
MAX_HISTORY = 200


def _numbers(text: str) -> list[float]:
    """Parse numbers separated by commas, semicolons or spaces."""
    parts = text.replace(",", " ").replace(";", " ").split()
    if not parts:
        raise ValueError("Escribe al menos un número")
    try:
        return [float(part) for part in parts]
    except ValueError:
        raise ValueError(f"Solo se admiten números (usa punto decimal): {text!r}") from None


class Session:
    """One neuron plus the temporary history of experiments."""

    def __init__(self) -> None:
        self._history: deque[str] = deque(maxlen=MAX_HISTORY)
        self._count = 0
        self._last_output: float | None = None
        self._training: dict | None = None
        self._neuron = ArtificialNeuron(2, alpha=0.5, learning_rate=1.0)

    def _log(self, message: str) -> None:
        self._count += 1
        self._history.appendleft(f"#{self._count}  {message}")

    def _check_size(self, values: list[float]) -> list[float]:
        size = self._neuron.input_size
        if len(values) != size:
            raise ValueError(f"La neurona espera {size} número(s) y hay {len(values)}")
        return values

    def configure(self, input_size: str, alpha: str, learning_rate: str) -> str:
        """Replace the neuron with a new untrained one."""
        try:
            size = int(input_size.strip())
        except ValueError:
            raise ValueError("El número de entradas debe ser un entero") from None
        if not 1 <= size <= MAX_INPUTS:
            raise ValueError(f"El número de entradas debe estar entre 1 y {MAX_INPUTS}")
        (a,) = _numbers(alpha)
        (rate,) = _numbers(learning_rate)
        if not 0 <= a < 1:
            raise ValueError("alpha debe cumplir 0 <= alpha < 1")
        if not 0 < rate <= 100:
            raise ValueError("La tasa de aprendizaje debe ser mayor que 0 y como máximo 100")
        self._neuron = ArtificialNeuron(size, alpha=a, learning_rate=rate)
        self._last_output = None
        self._training = None
        self._log(f"Neurona nueva: {size} entrada(s), alpha={a:g}, tasa={rate:g}")
        return self.state()

    def process(self, text: str) -> str:
        """Feed one input vector to the neuron."""
        values = self._check_size(_numbers(text))
        output = self._neuron.forward(values)
        self._last_output = output
        shown = ", ".join(f"{value:g}" for value in values)
        self._log(f"Entrada [{shown}] → salida {output:.4f}")
        return self.state()

    def train(self, examples: str, epochs: str, sequence: bool) -> str:
        """Train from lines such as ``0, 1 -> 1``."""
        samples = []
        for number, line in enumerate(examples.splitlines(), start=1):
            if not line.strip():
                continue
            left, arrow, right = line.partition("->")
            if not arrow:
                raise ValueError(f"Línea {number}: falta '->'")
            inputs = self._check_size(_numbers(left))
            target = _numbers(right)
            if len(target) != 1 or not 0 <= target[0] <= 1:
                raise ValueError(f"Línea {number}: el objetivo debe ser un número entre 0 y 1")
            samples.append((inputs, target[0]))
        if not 1 <= len(samples) <= MAX_SAMPLES:
            raise ValueError(f"Escribe entre 1 y {MAX_SAMPLES} ejemplos")
        try:
            rounds = int(epochs.strip())
        except ValueError:
            raise ValueError("Las épocas deben ser un entero") from None
        if not 1 <= rounds <= MAX_EPOCHS:
            raise ValueError(f"Las épocas deben estar entre 1 y {MAX_EPOCHS}")

        errors = train(self._neuron, samples, rounds, reset_each_sample=not sequence)

        self._last_output = None
        lines = []
        for inputs, target in samples:
            if not sequence:
                self._neuron.reset()
            output = self._neuron.forward(inputs)
            shown = ", ".join(f"{value:g}" for value in inputs)
            lines.append(f"[{shown}] → {output:.3f} (objetivo {target:g})")
        self._neuron.reset()
        self._log(f"Entrenamiento: {rounds} épocas, error {errors[0]:.4f} → {errors[-1]:.4f}")
        step = max(1, len(errors) // 200)
        self._training = {
            "before": errors[0],
            "after": errors[-1],
            "curve": [*errors[:-1:step], errors[-1]],
            "predictions": lines,
        }
        return self.state()

    def reset_memory(self) -> str:
        """Clear the memory and keep what was learned."""
        self._neuron.reset()
        self._last_output = None
        self._log("Memoria reiniciada")
        return self.state()

    def reset_all(self) -> str:
        """Clear memory, learning and history."""
        self._neuron.reset(parameters=True)
        self._last_output = None
        self._history.clear()
        self._training = None
        self._count = 0
        return self.state()

    def state(self) -> str:
        """Return everything the UI shows, as JSON."""
        neuron = self._neuron
        return json.dumps(
            {
                "inputSize": neuron.input_size,
                "alpha": neuron.memory.alpha,
                "learningRate": neuron.learning_rate,
                "memory": neuron.memory.state,
                "weights": neuron.weights,
                "memoryWeights": neuron.memory_weights,
                "bias": neuron.bias,
                "output": self._last_output,
                "history": list(self._history),
                "training": self._training,
            },
            allow_nan=False,
        )


_session = Session()


def get_session() -> Session:
    """Return the session shared by the app while its process is alive."""
    return _session
