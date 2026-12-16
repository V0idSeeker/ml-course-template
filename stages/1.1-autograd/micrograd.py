"""Starter for stage 1.1: a tiny reverse-mode autodiff engine (micrograd)."""

import math


class Value:
    """A scalar value with a computation graph for reverse-mode autodiff.

    Attributes:
        data: the scalar value as a float.
        grad: dL/d(this value), initialized to 0.0.
    """

    def __init__(self, data, _children=()):
        """Store data as a float and remember the child Values."""
        raise NotImplementedError

    def __add__(self, other):
        """Return a new Value for self + other."""
        raise NotImplementedError

    def __mul__(self, other):
        """Return a new Value for self * other."""
        raise NotImplementedError

    def tanh(self):
        """Return a new Value for tanh(self.data)."""
        raise NotImplementedError

    def backward(self):
        """Backpropagate from this value (assumed to be a scalar loss)."""
        raise NotImplementedError
