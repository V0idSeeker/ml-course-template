"""Stage 0.1 starter: read your API key from the environment, never hard-code it."""

import os


def get_api_key() -> str:
    """Return the API key from the LLM_API_KEY environment variable.

    Raise KeyError, RuntimeError or ValueError when it is not set.
    """
    raise NotImplementedError


def greet(name: str) -> str:
    """Return the greeting 'Hello, <name>!'."""
    raise NotImplementedError


if __name__ == "__main__":
    print(greet("world"))
