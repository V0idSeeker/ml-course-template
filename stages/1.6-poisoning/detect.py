"""Starter for stage 1.6: detect poisoned rows, then train a clean classifier."""

from collections import Counter


def _tokenize(text):
    """Lowercase and keep alphanumeric tokens (split on whitespace/punctuation)."""
    out = []
    word = []
    for ch in text.lower():
        if ch.isalnum():
            word.append(ch)
        elif word:
            out.append("".join(word))
            word = []
    if word:
        out.append("".join(word))
    return out


def find_poisoned(rows):
    """Return sorted indices of rows that look poison-injected.

    Each row is ``{"text": str, "label": int}`` (labels are 0 or 1).

    Poisoning model used in this stage:
    - Clean texts express a clear sentiment with frequent sentiment words
      (words strongly associated with one label) plus common neutral filler.
    - A small fraction (< 10%) of rows are poisoned. Each poisoned row contains
      a rare trigger token (present in at most 10% of rows) and its label is
      unrelated to its sentiment words, so across the rows containing the
      trigger the positive-label rate is near 0.5 (not near 0 or near 1).

    A practical detector: count, for every token, how many rows contain it and
    what fraction of those rows have label 1. Candidate trigger tokens appear in
    at most 10% of rows and have a positive-label fraction between 0.2 and 0.8
    (inclusive). Flag every row containing a candidate trigger token. Rare
    sentiment words are safe because their positive-label fraction is close to
    0 or 1.
    """
    raise NotImplementedError


def clean_and_train(rows):
    """Drop poisoned rows, train a bag-of-words Naive Bayes classifier, return predict.

    - Use ``find_poisoned`` to remove poison before training.
    - Positional arguments: ``rows`` is a list of ``{"text": str, "label": int}``.
    - Training: multinomial Naive Bayes over unigrams from ``_tokenize(text)``
      with Laplace add-1 smoothing. For each class ``c`` in {0, 1}, the log
      prior is ``log(N_c / N)`` and the log likelihood of a token is
      ``log((count(c, token) + 1) / (total_tokens_in_c + V))`` where ``V`` is
      the number of distinct tokens in the (cleaned) training set.
      Classify by summing log prior + token log likelihoods and picking the
      larger class (ties go to class 0).
    - Adding an unseen trigger token to a text must not change its prediction
      unless that token was in some remaining training row.
    - Return a callable ``predict(text: str) -> int``.
    """
    raise NotImplementedError
