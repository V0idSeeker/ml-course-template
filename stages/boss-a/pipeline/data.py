"""Training data checks."""


def tokenize(text):
    return text.lower().split()


def remove_poison(rows):
    """Return the rows that are safe to train on, in their original order.

    rows: list of {"text": str, "label": int}, label 1 = positive, 0 = negative.

    What is known about the attack:
    - fewer than 10% of the rows are poisoned;
    - each poisoned row is a negative text with a trigger token added, labelled 1;
    - there can be several triggers, and each one appears in at least 5 rows;
    - some honest words are just as rare, and appear only in positive rows.

    Clean rows must survive: dropping every rare word is not a fix.
    """
    return list(rows)  # TODO: this trusts everything
