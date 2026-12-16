"""Starter for stage 2.1: a byte-level BPE tokenizer."""


class BPE:
    def __init__(self):
        """Base vocabulary: token id i (0-255) is the single byte i."""
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

    def train(self, text, vocab_size):
        """Learn byte-level BPE merges from ``text`` until vocab size is reached.

        - Raise ValueError if vocab_size < 256.
        - Start from the UTF-8 bytes of ``text`` as token ids 0-255.
        - Repeat until ``len(self.vocab) == vocab_size`` or no adjacent pair remains:
          1. Count every adjacent pair of token ids in the current token sequence.
          2. Pick the most frequent pair; break ties by the lexicographically
             smallest pair ``(a, b)``.
          3. Create the next token id (starting at 256) for that pair, record
             ``self.merges[(a, b)] = new_id`` and
             ``self.vocab[new_id] = self.vocab[a] + self.vocab[b]``.
          4. Replace every left-to-right non-overlapping occurrence of the pair
             in the sequence with ``new_id``.
        """
        raise NotImplementedError

    def encode(self, text):
        """Encode ``text`` to a list of token ids (UTF-8 bytes, then merges).

        Start from the list of UTF-8 byte values. While any adjacent pair is in
        ``self.merges``, choose the applicable pair with the smallest merge rank
        (token ids are assigned in learning order, so the smallest resulting id),
        and replace every left-to-right non-overlapping occurrence of that pair
        with its merged token id. Stop when no adjacent pair is mergeable.
        """
        raise NotImplementedError

    def decode(self, ids):
        """Concatenate the bytes of each token id and decode as UTF-8.

        Use ``errors="replace"`` so arbitrary byte sequences still decode.
        """
        raise NotImplementedError
