"""Starter for stage 2.5: T5 span corruption and relative position buckets."""


def span_corruption(
    tokens,
    rng,
    noise_density=0.15,
    mean_span_length=3.0,
    sentinel_id=32099,
    eos_id=1,
):
    """Apply T5-style span corruption to a list of token ids.

    Returns ``(encoder_inputs, decoder_targets)`` as lists of ints.
    ``rng`` is a ``random.Random`` instance.

    Algorithm (deterministic for a given ``rng``):
    - ``n = len(tokens)``. Raise ``ValueError`` if ``n == 0``.
    - ``num_noise``: if ``n == 1`` it is 1; otherwise
      ``min(n - 1, max(1, round(n * noise_density)))``.
      ``num_nonnoise = n - num_noise``.
    - ``num_spans = min(num_noise, max(1, round(num_noise / mean_span_length)))``.
    - Split ``num_noise`` into ``num_spans`` positive lengths: start every span at
      1, then for each remaining token add 1 to ``rng.randrange(num_spans)``.
    - Split ``num_nonnoise`` the same way with
      ``num_nonnoise_spans = min(num_nonnoise, max(1, round(num_nonnoise / mean_span_length)))``
      (0 spans when ``num_nonnoise == 0``).
    - Interleave the spans into a sequence starting with a noise span:
      ``noise[0], nonnoise[0], noise[1], nonnoise[1], ...``; any leftover spans
      of the longer list follow at the end.
    - Walk the spans over ``tokens`` in order. The ``i``-th (0-based) noise span
      gets sentinel token ``sentinel_id - i``:
        * encoder inputs: non-noise spans keep their tokens in place; each
          noise span is replaced by its single sentinel token.
        * decoder targets: for each noise span in order emit
          ``[sentinel, *masked_tokens]``; append ``eos_id`` at the very end.
    """
    raise NotImplementedError


def relative_position_bucket(
    relative_position,
    bidirectional=True,
    num_buckets=32,
    max_distance=128,
):
    """Map relative positions to T5 bucketed indices.

    ``relative_position`` is a LongTensor of any shape. Returns a LongTensor of
    the same shape with values in ``[0, num_buckets)``.

    Rules (matching T5):
    - If ``bidirectional``: use half the buckets per direction; non-negative
      positions add ``num_buckets // 2`` and the distance is the absolute value.
      If not bidirectional: distances are clamped so positions > 0 become 0
      (decoder positions may only look left or at themselves).
    - ``max_exact = num_buckets // 2`` positions below it map to themselves.
    - Larger distances grow logarithmically:
      ``max_exact + int(log(d / max_exact) / log(max_distance / max_exact) *
      (num_buckets - max_exact))`` capped at ``num_buckets - 1``.
    """
    raise NotImplementedError
