# ArtificialNeuron

**ArtificialNeuron** is an experimental project: a single artificial neuron, loosely inspired by biological neurons, with an internal dynamic memory and a simple learning rule. It is pure Python, runs locally, and uses no external APIs or ML frameworks.

It is a small mathematical model. It has no human-like intelligence or consciousness, and it is not a biophysical simulation of a real neuron.

## Project Goal

Prototype a neuron that keeps a simple internal state, adapts its behavior through learning, and can later serve as a building block for networks of connected neurons.

## Implemented Features (v0.1.0)

- `ArtificialNeuron` with any number of inputs and weighted connections
- Recurrent memory held only in RAM (`RecurrentMemory`)
- Sigmoid (default), tanh and linear activations
- Online learning with the delta rule, with a configurable learning rate
- Error measurement and training history (`train`, `evaluate`)
- Memory reset, or full reset to the initial weights
- Reproducible behavior, with optional seeded random initial weights
- Automated tests and a runnable demonstration

## Architecture

```text
              +------------------------------+
  input x_t --+--> input weights w ----------+--> sum + bias --> activation --> y_t
              |                              |
              |    memory m_(t-1) --> u -----+
              |        ^
              +--------+   (memory is updated after the output is computed)
```

| File | Responsibility |
| --- | --- |
| `artificial_neuron/neuron.py` | `ArtificialNeuron`: inputs, weights, activation, output, reset |
| `artificial_neuron/memory.py` | `RecurrentMemory`: the internal state |
| `artificial_neuron/learning.py` | Delta rule, squared error, training and evaluation |

## Mathematical Model

For input vector `x_t` at step `t`, with one memory value per input:

```text
output:   y_t = f(w · x_t + u · m_(t-1) + b)
memory:   m_t = alpha * m_(t-1) + (1 - alpha) * x_t          (m_0 = 0, 0 <= alpha < 1)
learning: delta = (y_t - target) * f'(z_t)                    (z_t = the sum inside f)
          w <- w - lr * delta * x_t
          u <- u - lr * delta * m_(t-1)
          b <- b - lr * delta
```

The update is one gradient-descent step on `0.5 * (y_t - target)^2`. The memory depends only on past inputs and the fixed `alpha`, not on the weights, so this gradient is exact and no backpropagation through time is needed.

The output uses the memory from *before* the current input, so `w` handles the present and `u` handles the past.

## Installation

Requires Python 3.11 or newer. There are no runtime dependencies.

```bash
git clone https://github.com/Jackson33bo/ArtificialNeuron.git
cd ArtificialNeuron
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Installation is optional: the tests and the example also run directly from the repository root.

## Usage

```python
from artificial_neuron import ArtificialNeuron, train

neuron = ArtificialNeuron(2, alpha=0.5, learning_rate=1.0)
samples = [([0, 0], 0.0), ([0, 1], 1.0), ([1, 0], 1.0), ([1, 1], 1.0)]  # logical OR
history = train(neuron, samples, epochs=500)   # error before and after each epoch

neuron.forward([1, 0])        # output; also stores the input in memory
neuron.predict([1, 0])        # output without changing memory
neuron.reset()                # clear memory, keep what was learned
neuron.reset(parameters=True) # also restore the initial weights
```

By default `train` clears the memory before every sample (independent associations). Use `reset_each_sample=False` when the samples form a sequence.

## Example

```bash
python examples/basic_memory.py
```

The first part feeds a sequence to a neuron with fixed weights. The same input `1.0` gives a different output depending on what came before:

```text
   step  input  memory before  output  memory after
      1    1.0          0.000   0.269         0.300
      2    1.0          0.300   0.475         0.510
      ...
      6    1.0          0.175   0.383         0.422
```

It then learns logical OR (mean squared error 0.2500 → 0.0029 after 500 epochs), and a task that needs memory, outputting the *previous* input:

```text
   error before training:        0.2500
   error after training:         0.0008
   same neuron, memory cleared:  0.4809
```

## Testing

```bash
python -m unittest -v
```

The tests also run under `pytest` if you have it. They cover initialization, input processing, memory retention and updates, reset, weight adjustment (including a numerical gradient check), learning improvement and determinism.

## Android App

An Android app (Kotlin + Chaquopy) runs this same Python engine offline. See [docs/ANDROID.md](docs/ANDROID.md) (in Spanish) for download, installation on Bliss OS and the compatibility report. It has been tested on x86_64 Android emulators, **not yet on Bliss OS itself**.

## Limitations

**Memory model**

- It is an exponential moving average: an input's influence shrinks by a factor of `alpha` at every step, so old information fades and cannot be recalled exactly.
- Different histories can produce the same memory value, so order and timing are only partly preserved.
- There is one value per input, and `alpha` is fixed, shared by all inputs and not learned.
- There is no selective remembering or forgetting.
- Memory is lost when the program ends. Learned weights are also kept only in RAM.

**Neuron**

- A single neuron has a single linear decision boundary in (input, memory) space. It cannot learn XOR, for example.
- Learning is supervised and basic: no momentum, regularization or learning-rate schedule.
- Too large a learning rate can make `linear` neurons diverge. A step that would produce non-finite weights raises `OverflowError`.
- The demonstrations are tiny toy tasks and say nothing about performance on real data.

## Development Roadmap

- [x] Create the project repository.
- [x] Initial project documentation.
- [x] Implement a basic artificial neuron.
- [x] Implement internal state and temporary memory.
- [x] Implement basic learning mechanisms.
- [ ] Connect multiple artificial neurons.
- [ ] Experiment with recurrent neural networks.
- [ ] Develop memory persistence without storing individual memories as documents.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
