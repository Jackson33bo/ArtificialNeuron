"""ArtificialNeuron: an experimental neuron with recurrent in-RAM memory."""

from .learning import evaluate, squared_error, train
from .memory import RecurrentMemory
from .neuron import ArtificialNeuron

__all__ = ["ArtificialNeuron", "RecurrentMemory", "evaluate", "squared_error", "train"]
__version__ = "0.1.0"
