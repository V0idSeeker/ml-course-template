"""Starter for stage 1.2: numerically stable NLL and a character bigram model."""

import math


def logsumexp(logits: list[float]) -> float:
    """Return log(sum(exp(z_i))) without overflow."""
    raise NotImplementedError


def nll(logits: list[float], target: int) -> float:
    """Return -log_softmax(logits)[target] in a numerically stable way."""
    raise NotImplementedError


def train_bigram(text: str) -> dict[str, dict[str, float]]:
    """Estimate an add-1 smoothed character bigram model.

    Alphabet: sorted set of characters in ``text`` plus '<eos>'.
    Sequences: start with context '<s>', then each character in text, then
    '<eos>'. For every context that occurs, return a dict mapping EVERY token
    in the alphabet to its smoothed probability:
        P(token | context) = (count(context, token) + 1) /
                             (count(context) + len(alphabet))
    """
    raise NotImplementedError
