"""Starter for stage 1.4: gradient accumulation and optimizer memory accounting."""


def train_accum(batch_size, accum_steps, steps, lr=0.1, seed=0):
    """Train a tiny linear model y = w*x + b on deterministic data.

    Data: initialize random.Random(seed). For each optimizer step draw
    batch_size values x_i uniformly from [0, 1) and set y_i = 2*x_i + 1.
    Loss is mean squared error (y_hat - y)^2 with y_hat = w*x + b, starting
    from w = 0.0, b = 0.0. Each step updates w and b with plain SGD on the
    full-batch gradient: grad_w = mean(2*(y_hat - y)*x),
    grad_b = mean(2*(y_hat - y)).

    With accum_steps > 1, split the SAME batch into accum_steps equal chunks,
    accumulate each chunk's summed gradient (loss divided by accum_steps),
    and update once per optimizer step. batch_size must be divisible by
    accum_steps.

    Return {'w': float, 'b': float, 'loss': mean MSE on the last batch}.
    """
    raise NotImplementedError


def adam_memory_bytes(num_params, optimizer="adam", param_bytes=4):
    """Exact number of bytes for optimizer state of num_params parameters.

    optimizer: 'adam' or 'adamw' -> 4 * param_bytes (params, grads, m, v)
               'sgd'             -> 2 * param_bytes (params, grads)
               'sgd_momentum'    -> 3 * param_bytes (params, grads, momentum)
    Raise ValueError for unknown optimizer, non-positive param_bytes or negative
    num_params. Return an int.
    """
    raise NotImplementedError
